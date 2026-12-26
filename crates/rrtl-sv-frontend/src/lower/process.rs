//! Lower one Verilog process in source order. A blocking write changes later
//! reads in this process immediately. A nonblocking write captures its RHS now
//! and changes the destination only after all blocking writes have completed.
use super::*;

type Constants = HashMap<String, u128>;

#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum Region {
    Active,
    Nonblocking,
}

use Region::{Active, Nonblocking};
type Key = (Signal, Region);
type Values = HashMap<Key, Assignment>;

#[derive(Clone)]
struct Assignment {
    expr: Expr,
    // Possible and definite writes per 128-bit chunk. Only combinational
    // assignments need this information. A clocked value can always hold.
    writes: Vec<(u128, u128)>,
}

impl Assignment {
    fn new(expr: Expr) -> Self {
        Self {
            expr,
            writes: Vec::new(),
        }
    }

    fn mark_written(&mut self, mut lo: Width, mut width: Width) {
        while width != 0 {
            let chunk = (lo / 128) as usize;
            let shift = lo % 128;
            let bits = width.min(128 - shift);
            let mask = value_mask(bits) << shift;
            if self.writes.len() <= chunk {
                self.writes.resize(chunk + 1, (0, 0));
            }
            self.writes[chunk].0 |= mask;
            self.writes[chunk].1 |= mask;
            lo += bits;
            width -= bits;
        }
    }

    fn join(mut self, test: &Expr, branch: Self) -> Self {
        // A later unconditional write can still make a bit definite.
        if self.writes.len() < branch.writes.len() {
            self.writes.resize(branch.writes.len(), (0, 0));
        }
        for (i, (possible, definite)) in self.writes.iter_mut().enumerate() {
            let (other, certain) = branch.writes.get(i).copied().unwrap_or_default();
            *possible |= other;
            *definite &= certain;
        }
        if branch.expr != self.expr {
            self.expr = mux(test.clone(), branch.expr, self.expr);
        }
        self
    }

    fn conditional_bit(&self) -> Option<usize> {
        self.writes
            .iter()
            .enumerate()
            .find_map(|(i, &(possible, definite))| {
                let partial = possible & !definite;
                (partial != 0).then(|| i * 128 + partial.trailing_zeros() as usize)
            })
    }
}

fn selected_lsb(dst: &SvLvalue, consts: &Constants) -> Result<Width, ErrorReport> {
    match dst {
        SvLvalue::Bit { index: lo, .. } | SvLvalue::Slice { lsb: lo, .. } => {
            const_index(lo, consts, "E_SV_LVALUE")
        }
        _ => Ok(0),
    }
}

pub(super) fn clocked_targets(items: &[SvItem]) -> HashSet<String> {
    let mut names = HashSet::new();
    for item in items {
        if let SvItem::AlwaysFf(always) = item {
            // Even a blocking output has to hold its value between edges.
            visit_targets(&always.body, &mut |name, _| {
                names.insert(name.to_owned());
            });
        }
    }
    names
}

fn visit_targets(stmts: &[SvStmt], visit: &mut impl FnMut(&str, bool)) {
    for stmt in stmts {
        match stmt {
            SvStmt::Assign {
                dst, nonblocking, ..
            } => visit(lvalue_base_name(dst), *nonblocking),
            SvStmt::ConcatAssign {
                parts, nonblocking, ..
            } => {
                for part in parts {
                    visit(lvalue_base_name(part), *nonblocking);
                }
            }
            SvStmt::If {
                then_stmts,
                else_stmts,
                ..
            } => {
                visit_targets(then_stmts, visit);
                visit_targets(else_stmts, visit);
            }
            SvStmt::For { body, .. } => visit_targets(body, visit),
            SvStmt::Case { items, .. } => {
                for item in items {
                    visit_targets(&item.stmts, visit);
                }
            }
            SvStmt::Assert { .. } | SvStmt::Cover { .. } | SvStmt::Nop => {}
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Coverage {
    Partial,
    Exhaustive,
    FullCase,
}

struct Process<'a, 'd> {
    symbols: &'a Symbols,
    builder: &'a mut rrtl_core::ModuleBuilder<'d>,
    occupied: &'a mut HashSet<String>,
    clock: Option<Signal>,
    blocking: HashSet<Signal>,
    // A partial or conditional NBA must preserve the final blocking value of
    // the untouched bits, including blocking writes that appear *after* it.
    final_active: HashMap<Signal, Signal>,
}

pub(super) fn lower(
    stmts: &[SvStmt],
    edge: Option<&SvAlwaysFf>,
    symbols: &Symbols,
    consts: &Constants,
    builder: &mut rrtl_core::ModuleBuilder<'_>,
    occupied: &mut HashSet<String>,
) -> Result<(), ErrorReport> {
    let clock = edge
        .map(|always| {
            symbols
                .get(&always.clock)
                .map(|s| s.signal)
                .ok_or_else(|| err("E_SV_CLOCK", format!("unknown clock '{}'", always.clock)))
        })
        .transpose()?;
    let mut blocking = HashSet::new();
    if clock.is_some() {
        visit_targets(stmts, &mut |name, nba| {
            if !nba {
                if let Some(symbol) = symbols.get(name) {
                    blocking.insert(symbol.signal);
                }
            }
        });
    }
    let mut process = Process {
        symbols,
        builder,
        occupied,
        clock,
        blocking,
        final_active: HashMap::new(),
    };
    let mut values = Values::new();
    if let Some(reset) = edge.and_then(|e| e.async_reset.as_ref()) {
        process.async_reset(stmts, reset, consts, &mut values)?;
    } else {
        // A synchronous "if" is ordinary procedural control. A constant
        // assignment in its first arm gives it no priority over later writes.
        process.statements(stmts, consts, &mut values, None)?;
    }
    for (signal, wire) in process.final_active {
        let value = values
            .get(&(signal, Active))
            .map(|v| v.expr.clone())
            .unwrap_or_else(|| signal.value());
        process.builder.assign(wire, value);
    }
    let mut signals: Vec<_> = values.keys().map(|(signal, _)| *signal).collect();
    signals.sort_by_key(|s| s.id.0);
    signals.dedup();
    for signal in signals {
        let assignment = values
            .remove(&(signal, Nonblocking))
            .or_else(|| values.remove(&(signal, Active)))
            .unwrap();
        if let Some(bit) = assignment.conditional_bit() {
            let name = symbols
                .iter()
                .find(|(_, symbol)| symbol.signal == signal)
                .map(|(name, _)| name.as_str())
                .unwrap_or("signal");
            return Err(err("E_SV_LATCH", format!(
                "combinational assignment leaves '{name}[{bit}]' unchanged on some paths. Assign a default value"
            )));
        }
        let expr = assignment.expr;
        if let Some(clock) = clock {
            process.builder.clock(signal, clock);
            // Recover a synchronous reset only from this register's final
            // priority mux. Other writes and effects keep their own guards.
            let mut next = expr;
            if edge.and_then(|e| e.async_reset.as_ref()).is_none() {
                if let Expr::Mux {
                    cond,
                    then_expr,
                    else_expr,
                } = &next
                {
                    if let (Expr::Signal(reset), Expr::Lit { value, .. }) = (&**cond, &**then_expr)
                    {
                        process.builder.reset(signal, *reset, *value);
                        next = (**else_expr).clone();
                    }
                }
            }
            process
                .builder
                .next(signal, coerce_expr_to_signal_type(next, signal, symbols)?);
        } else {
            process
                .builder
                .assign(signal, coerce_expr_to_signal_type(expr, signal, symbols)?);
        }
    }
    Ok(())
}

impl Process<'_, '_> {
    fn wire(&mut self, ty: BitType) -> Signal {
        let mut index = self.occupied.len();
        loop {
            let name = format!("__rrtl_proc_{index}");
            if self.occupied.insert(name.clone()) {
                return self.builder.wire(name, ty);
            }
            index += 1;
        }
    }

    // Extract a typed wire at a reuse point. Substituting whole expression
    // trees recursively makes loops like a CRC update grow exponentially.
    fn share(&mut self, expr: &mut Expr, ty: BitType) {
        if !matches!(expr, Expr::Lit { .. } | Expr::Signal(_)) {
            let wire = self.wire(ty);
            self.builder
                .assign(wire, std::mem::replace(expr, wire.value()));
        }
    }

    // Resolve only the reads in this newly lowered expression. Previously
    // captured expressions already refer to the values at their own statement.
    fn read(&mut self, mut expr: Expr, values: &mut Values) -> Expr {
        fn resolve(process: &mut Process<'_, '_>, expr: &mut Expr, values: &mut Values) {
            use Expr::*;
            match expr {
                Lit { .. } => {}
                Signal(s) => {
                    if let Some(value) = values.get_mut(&(*s, Active)) {
                        process.share(&mut value.expr, process.symbols.by_signal[s]);
                        *expr = value.expr.clone();
                    }
                }
                Not(a)
                | Slice { expr: a, .. }
                | Zext { expr: a, .. }
                | Sext { expr: a, .. }
                | Trunc { expr: a, .. }
                | Cast { expr: a, .. }
                | MemRead { addr: a, .. } => resolve(process, a, values),
                And(a, b)
                | Or(a, b)
                | Xor(a, b)
                | Add(a, b)
                | Sub(a, b)
                | Mul(a, b)
                | Eq(a, b)
                | Ne(a, b)
                | Lt(a, b) => {
                    resolve(process, a, values);
                    resolve(process, b, values);
                }
                Mux {
                    cond,
                    then_expr,
                    else_expr,
                } => {
                    resolve(process, cond, values);
                    resolve(process, then_expr, values);
                    resolve(process, else_expr, values);
                }
                Concat(parts) => {
                    for part in parts {
                        resolve(process, part, values);
                    }
                }
            }
        }
        if self.clock.is_none() || !self.blocking.is_empty() {
            resolve(self, &mut expr, values);
        }
        expr
    }

    fn prior(&mut self, key: Key, values: &Values) -> Assignment {
        let (signal, region) = key;
        if let Some(value) = values.get(&key) {
            return value.clone();
        }
        if region == Nonblocking && self.blocking.contains(&signal) {
            if let Some(wire) = self.final_active.get(&signal) {
                return Assignment::new(wire.value());
            }
            let wire = self.wire(self.symbols.by_signal[&signal]);
            self.final_active.insert(signal, wire);
            return Assignment::new(wire.value());
        }
        Assignment::new(signal.value())
    }

    fn async_reset(
        &mut self,
        stmts: &[SvStmt],
        edge: &SvResetEdge,
        consts: &Constants,
        values: &mut Values,
    ) -> Result<(), ErrorReport> {
        let [SvStmt::If {
            cond,
            then_stmts,
            else_stmts,
        }] = stmts
        else {
            return Err(err(
                "E_SV_RESET_EDGE",
                "an asynchronous reset requires a top-level if",
            ));
        };
        let Some((name, active_low)) = reset_condition(cond) else {
            return Err(err(
                "E_SV_RESET_EDGE",
                "expected a reset signal as the if condition",
            ));
        };
        if edge.signal != name || edge.active_low != active_low {
            return Err(err(
                "E_SV_RESET_EDGE",
                "async reset edge and if reset condition disagree",
            ));
        }
        let reset = self
            .symbols
            .get(&name)
            .ok_or_else(|| err("E_SV_RESET", format!("unknown reset '{name}'")))?
            .signal;
        let assignments = reset_branch_const_assignments(then_stmts, consts)?
            .ok_or_else(|| err("E_SV_RESET", "asynchronous reset values must be constant"))?;
        let mut resets = std::collections::BTreeMap::new();
        for assignment in assignments {
            let name = signal_lvalue_name(assignment.dst, self.symbols)?;
            let (value, covered) = resets.entry(name.clone()).or_insert((0i128, 0u128));
            *value = const_lvalue_assignment_value(
                assignment.dst,
                assignment.expr,
                *value,
                self.symbols,
                &assignment.consts,
            )?;
            // Initial-value lowering above checked that this selection
            // fits the u128 reset literal.
            let lo = selected_lsb(assignment.dst, &assignment.consts)?;
            let width = lvalue_width(assignment.dst, self.symbols, &assignment.consts)?;
            *covered |= value_mask(width) << lo;
        }
        let enabled = not_expr(lower_cond(cond, self.symbols, consts)?);
        self.statements(else_stmts, consts, values, Some(enabled.clone()))?;
        let reset_signals: HashSet<_> = resets
            .keys()
            .map(|name| self.symbols[name].signal)
            .collect();
        for (&(s, _), v) in values.iter_mut() {
            if !reset_signals.contains(&s) {
                v.expr = mux(enabled.clone(), v.expr.clone(), s.value());
            }
        }
        for (name, (value, covered)) in resets {
            let sym = self.symbols[&name];
            if covered != value_mask(sym.ty.width) {
                return Err(err(
                    "E_SV_RESET",
                    "partial asynchronous reset leaves bits unspecified",
                ));
            }
            let reg = sym.signal;
            if active_low {
                self.builder.async_reset_low(reg, reset, value);
            } else {
                self.builder.async_reset(reg, reset, value);
            }
            values
                .entry((reg, Active))
                .or_insert_with(|| Assignment::new(reg.value()));
        }
        Ok(())
    }

    fn statements(
        &mut self,
        stmts: &[SvStmt],
        consts: &Constants,
        values: &mut Values,
        enable: Option<Expr>,
    ) -> Result<(), ErrorReport> {
        for stmt in stmts {
            match stmt {
                SvStmt::Assign {
                    dst,
                    nonblocking,
                    expr,
                } => {
                    self.assign(
                        std::slice::from_ref(dst),
                        *nonblocking,
                        expr,
                        consts,
                        values,
                        enable.clone(),
                    )?;
                }
                SvStmt::ConcatAssign {
                    parts,
                    nonblocking,
                    expr,
                } => {
                    self.assign(parts, *nonblocking, expr, consts, values, enable.clone())?;
                }
                SvStmt::For {
                    var,
                    init,
                    cmp,
                    bound,
                    step,
                    body,
                } => {
                    for iteration in
                        for_loop_iteration_consts(var, init, *cmp, bound, step, consts)?
                    {
                        self.statements(body, &iteration, values, enable.clone())?;
                    }
                }
                SvStmt::If {
                    cond,
                    then_stmts,
                    else_stmts,
                } => {
                    let cond = self.read(lower_cond(cond, self.symbols, consts)?, values);
                    self.branches(
                        vec![(cond, then_stmts)],
                        Some(else_stmts),
                        Coverage::Partial,
                        consts,
                        values,
                        enable.clone(),
                    )?;
                }
                SvStmt::Case {
                    kind,
                    full_case,
                    expr,
                    items,
                } => {
                    let ty = case_comparison_type(expr, items, self.symbols, consts)?;
                    let selector = lower_sized_expr(expr, ty, self.symbols, consts)?;
                    let mut branches = Vec::new();
                    let mut default = None;
                    for item in items {
                        if item.is_default {
                            if default.replace(item.stmts.as_slice()).is_some() {
                                return Err(err(
                                    "E_SV_CASE",
                                    "case statement has multiple default items",
                                ));
                            }
                        } else {
                            let test = case_match_expr(
                                *kind,
                                &selector,
                                ty,
                                &item.labels,
                                self.symbols,
                                consts,
                            )?;
                            branches.push((self.read(test, values), item.stmts.as_slice()));
                        }
                    }
                    let coverage = if default.is_some() {
                        Coverage::Exhaustive
                    } else if *full_case {
                        Coverage::FullCase
                    } else if case_is_exhaustive(expr, items, ty, self.symbols, consts)? {
                        Coverage::Exhaustive
                    } else {
                        Coverage::Partial
                    };
                    self.branches(branches, default, coverage, consts, values, enable.clone())?;
                }
                SvStmt::Assert {
                    name,
                    cond,
                    message,
                } => {
                    let cond = self.read(lower_cond(cond, self.symbols, consts)?, values);
                    let check = if let Some(guard) = enable.clone() {
                        not_expr(guard) | cond
                    } else {
                        cond
                    };
                    match (self.clock, message) {
                        (Some(clk), Some(msg)) => {
                            self.builder.assert_clocked_msg(name, clk, check, msg)
                        }
                        (Some(clk), None) => self.builder.assert_clocked(name, clk, check),
                        (None, Some(msg)) => self.builder.assert_msg(name, check, msg),
                        (None, None) => self.builder.assert(name, check),
                    }
                }
                SvStmt::Cover { name, cond } => {
                    let cond = self.read(lower_cond(cond, self.symbols, consts)?, values);
                    let check = combine_enable(enable.clone(), cond);
                    if let Some(clk) = self.clock {
                        self.builder.cover_clocked(name, clk, check);
                    } else {
                        self.builder.cover(name, check);
                    }
                }
                SvStmt::Nop => {}
            }
        }
        Ok(())
    }

    fn assign(
        &mut self,
        parts: &[SvLvalue],
        nonblocking: bool,
        rhs: &SvExpr,
        consts: &Constants,
        values: &mut Values,
        enable: Option<Expr>,
    ) -> Result<(), ErrorReport> {
        if self.clock.is_none() && nonblocking {
            return Err(err(
                "E_SV_ALWAYS_COMB_ASSIGN",
                "always_comb only supports blocking assignments",
            ));
        }
        let region = if nonblocking { Nonblocking } else { Active };
        if parts.is_empty() {
            return Err(err("E_SV_CONCAT", "empty concatenation target"));
        }
        let mut total = 0u32;
        let mut targets = Vec::new();
        for dst in parts {
            let memory = lvalue_is_memory(dst, self.symbols);
            let name = lvalue_base_name(dst);
            let symbol = self
                .symbols
                .get(name)
                .ok_or_else(|| err("E_SV_LVALUE", format!("unknown signal '{name}'")))?;
            let address = if memory {
                if !nonblocking {
                    return Err(err(
                        "E_SV_MEMORY",
                        "blocking writes to memory are unsupported",
                    ));
                }
                let (_, addr) = memory_lvalue_parts(dst, self.symbols)?;
                let addr = lower_mem_index(&addr, symbol.mem_addr_width, self.symbols, consts)?;
                Some(self.read(addr, values))
            } else {
                signal_lvalue_name(dst, self.symbols)?;
                None
            };
            let ty = if memory || matches!(dst, SvLvalue::Signal(_)) {
                symbol.ty
            } else {
                uint(lvalue_width(dst, self.symbols, consts)?)
            };
            total = total
                .checked_add(ty.width)
                .ok_or_else(|| err("E_SV_CONCAT", "concat-lvalue width exceeds range"))?;
            targets.push((dst, symbol.signal, ty, address));
        }
        // Capture every address and the complete RHS before changing any part
        // of a concatenated destination. This allows e.g. {a,b} = {b,a}.
        let combined = parts.len() > 1;
        let ty = if combined { uint(total) } else { targets[0].2 };
        let mut value = self.read(lower_assignment(rhs, ty, self.symbols, consts)?, values);
        if combined {
            self.share(&mut value, ty);
        }
        for (dst, signal, ty, address) in targets {
            total -= ty.width;
            let part = if combined {
                coerce_expr_to_type(value.clone().slice(total, ty.width), uint(ty.width), ty)
            } else {
                value.clone()
            };
            if let Some(addr) = address {
                self.builder.mem_write(
                    signal,
                    self.clock.unwrap(),
                    enable.clone().unwrap_or_else(|| lit_u(1, 1)),
                    addr,
                    part,
                );
                continue;
            }
            let key = (signal, region);
            let expr = if matches!(dst, SvLvalue::Signal(_)) {
                part
            } else {
                let mut base = if self.clock.is_none() && !values.contains_key(&key) {
                    lit_u(0, self.symbols.by_signal[&signal].width)
                } else {
                    self.prior(key, values).expr
                };
                self.share(&mut base, self.symbols.by_signal[&signal]);
                lower_lvalue_assignment_value(
                    dst,
                    part,
                    Some(ty.width),
                    base,
                    signal,
                    self.symbols,
                    consts,
                )?
            };
            let mut assignment = Assignment::new(expr);
            if self.clock.is_none() {
                if let Some(old) = values.remove(&key) {
                    assignment.writes = old.writes;
                }
                assignment.mark_written(selected_lsb(dst, consts)?, ty.width);
            }
            values.insert(key, assignment);
        }
        Ok(())
    }

    fn branches(
        &mut self,
        arms: Vec<(Expr, &[SvStmt])>,
        default: Option<&[SvStmt]>,
        coverage: Coverage,
        consts: &Constants,
        values: &mut Values,
        enable: Option<Expr>,
    ) -> Result<(), ErrorReport> {
        let mut prior_match: Option<Expr> = None;
        let mut results = Vec::with_capacity(arms.len());
        let mut keys = HashSet::new();
        for (test, stmts) in arms {
            // Muxes below encode first-match priority. Side effects such as
            // memory writes also need that priority in their enables.
            let guard = combine_enable(
                case_default_enable(enable.clone(), prior_match.clone()),
                test.clone(),
            );
            let mut branch = values.clone();
            self.statements(stmts, consts, &mut branch, Some(guard))?;
            keys.extend(branch.keys().copied());
            prior_match = Some(match prior_match {
                Some(previous) => previous | test.clone(),
                None => test.clone(),
            });
            results.push((test, branch));
        }
        let mut fallback = values.clone();
        if let Some(stmts) = default {
            self.statements(
                stmts,
                consts,
                &mut fallback,
                case_default_enable(enable, prior_match),
            )?;
            keys.extend(fallback.keys().copied());
        }
        let mut keys: Vec<_> = keys.into_iter().collect();
        keys.sort_by_key(|(s, region)| (s.id.0, *region));
        for key in keys {
            let needs_default = self.clock.is_none() && !values.contains_key(&key);
            let (mut value, fold) = if default.is_none()
                && !results.is_empty()
                && (coverage == Coverage::Exhaustive
                    || (coverage == Coverage::FullCase && needs_default))
            {
                // A proven decoder or explicit full_case assumption makes
                // the final match implicit. Preserve any pre-existing value.
                let (_, last) = results.last().unwrap();
                (self.prior(key, last), &results[..results.len() - 1])
            } else {
                (self.prior(key, &fallback), results.as_slice())
            };
            for (test, branch) in fold.iter().rev() {
                value = value.join(test, self.prior(key, branch));
            }
            values.insert(key, value);
        }
        Ok(())
    }
}
