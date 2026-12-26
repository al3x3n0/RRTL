use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

/// Both schedules use one private buffer per worker. Preserve every result so
/// a skipped instance, a different halt cycle or a wrong output fails the run.
pub fn compare_schedules(
    initial: &[i64],
    instances: usize,
    cores: usize,
    work: impl Fn(&mut [i64], usize) -> (usize, i64) + Sync,
) -> (usize, f64, f64) {
    let run = |dynamic: bool| {
        let next = AtomicUsize::new(0);
        let chunk = instances.div_ceil(cores);
        let start = Instant::now();
        let mut results = std::thread::scope(|scope| {
            let workers: Vec<_> = (0..cores)
                .map(|worker| {
                    let (next, work) = (&next, &work);
                    scope.spawn(move || {
                        let mut state = initial.to_vec();
                        let mut results = Vec::with_capacity(chunk);
                        let mut execute = |index| {
                            state.copy_from_slice(initial);
                            results.push((index, work(&mut state, index)));
                        };
                        if dynamic {
                            loop {
                                let index = next.fetch_add(1, Ordering::Relaxed);
                                if index >= instances {
                                    break;
                                }
                                execute(index);
                            }
                        } else {
                            for index in worker * chunk..((worker + 1) * chunk).min(instances) {
                                execute(index);
                            }
                        }
                        results
                    })
                })
                .collect();
            workers
                .into_iter()
                .flat_map(|w| w.join().unwrap())
                .collect::<Vec<_>>()
        });
        let elapsed = start.elapsed().as_secs_f64();
        results.sort_unstable_by_key(|r| r.0);
        assert!(results.iter().map(|r| r.0).eq(0..instances));
        (results, elapsed)
    };
    let (fixed, fixed_secs) = run(false);
    let (dynamic, dynamic_secs) = run(true);
    assert_eq!(fixed, dynamic, "batch schedules disagree");
    let cycles = fixed.into_iter().map(|(_, (cycles, _))| cycles).sum();
    (cycles, fixed_secs, dynamic_secs)
}
