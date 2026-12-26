// Verilator throughput harness for picorv32, mirroring the RRTL JIT bench
// (crates/rrtl-sim-ir/examples/picorv32_bench.rs) exactly: same program (loaded
// from picorv32_prog.hex), same 1-cycle-pulse memory protocol, same cycle count.
// MEM_LAT adds wait cycles per transaction. An optional third argument
// records the inputs and bus outputs for differential tests.
#include "Vpicorv32.h"
#include "verilated.h"
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

static const size_t MEMW = 4096; // words (power of two)

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    long n = (argc > 1) ? std::strtol(argv[1], nullptr, 10) : 5000000;
    const char* hex = (argc > 2) ? argv[2] : "picorv32_prog.hex";

    if (n <= 0) { std::fprintf(stderr, "expected positive cycle count\n"); return 1; }
    const char* lat = std::getenv("MEM_LAT");
    uint64_t latency = lat ? std::strtoull(lat, nullptr, 10) : 0;
    uint64_t wait = 0;
    std::ofstream trace;
    if (argc > 3) {
        trace.open(argv[3]);
        if (!trace) { std::fprintf(stderr, "cannot write %s\n", argv[3]); return 1; }
    }

    std::vector<uint32_t> mem(MEMW, 0);
    {
        std::ifstream f(hex);
        if (!f) { std::fprintf(stderr, "cannot open %s\n", hex); return 1; }
        std::string line;
        size_t i = 0;
        while (std::getline(f, line) && i < MEMW) {
            if (line.empty()) continue;
            mem[i++] = (uint32_t)std::strtoul(line.c_str(), nullptr, 16);
        }
    }

    Vpicorv32* top = new Vpicorv32;
    top->irq = 0;
    top->pcpi_wr = top->pcpi_rd = top->pcpi_wait = top->pcpi_ready = 0;
    top->clk = 0;
    top->resetn = 0;
    top->mem_ready = 0;
    top->mem_rdata = 0;
    top->eval();

    uint64_t prev_ready = 0, fetches = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (long c = 0; c < n; c++) {
        int resetn = (c >= 4) ? 1 : 0;
        uint64_t valid = top->mem_valid;
        uint64_t addr = top->mem_addr;
        uint64_t wstrb = top->mem_wstrb;
        uint64_t wdata = top->mem_wdata;

        bool request = valid && !prev_ready;
        uint64_t ready = request && wait == latency;
        wait = request && !ready ? wait + 1 : 0;
        uint64_t rdata = 0;
        if (ready) {
            size_t widx = ((size_t)(addr >> 2)) & (MEMW - 1);
            if (wstrb) {
                uint32_t w = mem[widx];
                for (int b = 0; b < 4; b++)
                    if (wstrb & (1u << b)) {
                        int sh = b * 8;
                        w = (w & ~(0xFFu << sh)) | (((uint32_t)(wdata >> sh) & 0xFF) << sh);
                    }
                mem[widx] = w;
            } else {
                rdata = mem[widx];
                fetches++;
            }
        }
        prev_ready = ready;

        top->resetn = resetn;
        top->mem_ready = ready;
        top->mem_rdata = (uint32_t)rdata;
        // one full clock period (posedge updates registers)
        top->clk = 0;
        top->eval();
        top->clk = 1;
        top->eval();
        if (top->trap) {
            std::fprintf(stderr, "unexpected trap at cycle %ld\n", c);
            top->final();
            delete top;
            return 1;
        }
        if (trace.is_open()) {
            trace << resetn << ' ' << ready << ' ' << rdata << ' '
                  << +top->trap << ' ' << +top->mem_valid << ' ' << +top->mem_instr << ' '
                  << top->mem_addr << ' ' << +top->mem_wstrb << ' ' << top->mem_wdata << ' '
                  << +top->mem_la_read << ' ' << +top->mem_la_write << ' '
                  << top->mem_la_addr << ' ' << +top->mem_la_wstrb << ' '
                  << top->mem_la_wdata << '\n';
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    top->final();
    if (trace.is_open()) {
        trace.close();
        delete top;
        return trace ? 0 : 1;
    }
    double dt = std::chrono::duration<double>(t1 - t0).count();
    std::printf("Verilator picorv32: %ld cycles, %llu mem reads, %.2f Mcyc/s (%.1f ms)\n",
                n, (unsigned long long)fetches, n / dt / 1e6, dt * 1e3);
    delete top;
    return 0;
}
