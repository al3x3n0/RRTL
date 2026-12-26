import json
import unittest

import pyrtl

from rrtl_pyrtl import export_block_json, simulate_trace


class RomExportTests(unittest.TestCase):
    def setUp(self):
        pyrtl.reset_working_block()

    def tearDown(self):
        pyrtl.reset_working_block()

    def assert_rom(self, data, *, bits=8, pad=False):
        addr = pyrtl.Input(2, "addr")
        rom = pyrtl.RomBlock(
            bitwidth=bits, addrwidth=2, romdata=data, name="rom",
            asynchronous=True, pad_with_zeros=pad,
        )
        out = pyrtl.Output(bits, "out")
        out <<= rom[addr]
        initial = json.loads(export_block_json())["memories"][0]["initial"]
        values = {row["addr"]: row["value"] for row in initial}
        trace = simulate_trace([{"addr": address} for address in range(4)])
        for address, step in enumerate(trace["steps"]):
            expected = step["outputs"]["out"]
            if isinstance(expected, str):
                expected = int(expected, 0)
            value = values.get(address, 0)
            self.assertTrue(-(1 << 127) <= value < 1 << 127, "v1 uses i128 literals")
            if bits < 128:
                self.assertGreaterEqual(value, 0)
            self.assertEqual(value & ((1 << bits) - 1), expected, f"ROM[{address}]")

    def test_function(self):
        self.assert_rom(lambda address: address * 11 + 3)

    def test_sparse_mapping_preserves_addresses(self):
        self.assert_rom({3: 17, 1: 92}, pad=True)

    def test_negative_words_are_bit_patterns(self):
        self.assert_rom([-1, 0, -128, 5])

    def test_full_width_word_preserves_bit_127(self):
        self.assert_rom([1 << 127, (1 << 128) - 1], bits=128, pad=True)

    def test_invalid_rom_entry_is_reported_at_export(self):
        rom = pyrtl.RomBlock(bitwidth=8, addrwidth=2, romdata=[256, 1, 2, 3])
        out = pyrtl.Output(8, "out")
        out <<= rom[pyrtl.Input(2, "addr")]
        with self.assertRaises(pyrtl.PyrtlError):
            export_block_json()
