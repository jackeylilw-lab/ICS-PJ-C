"""Additional ISA/exception checks; the course grader and answers stay unchanged."""

import argparse
import itertools
import json
import random
import shlex
import subprocess
import unittest


MASK = (1 << 64) - 1
LIMIT = 1 << 63
MEM_SIZE = 8192
REGISTERS = ('rax', 'rcx', 'rdx', 'rbx', 'rsp', 'rbp', 'rsi', 'rdi',
             'r8', 'r9', 'r10', 'r11', 'r12', 'r13', 'r14')
COMMAND = ['./cpu']


def word(value):
    return (value & MASK).to_bytes(8, 'little')


def signed(value):
    return value if value < LIMIT else value - (1 << 64)


def irmov(value, register):
    return bytes((0x30, 0xf0 | register)) + word(value)


def instruction(opcode, ra, rb):
    return bytes((opcode, (ra << 4) | rb))


def arithmetic(function, a, b):
    """Use unbounded Python integers as an independent overflow oracle."""
    if function == 0:
        mathematical = signed(b) + signed(a)
    elif function == 1:
        mathematical = signed(b) - signed(a)
    elif function == 2:
        mathematical = b & a
    else:
        mathematical = b ^ a
    result = mathematical & MASK
    overflow = function < 2 and not -LIMIT <= mathematical < LIMIT
    return signed(result), {'ZF': int(result == 0), 'SF': int(result >= LIMIT),
                            'OF': int(overflow)}


def condition(function, cc):
    less = bool(cc['SF']) != bool(cc['OF'])
    equal = bool(cc['ZF'])
    return (True, less or equal, less, equal, not equal,
            not less, not less and not equal)[function]


class EdgeTests(unittest.TestCase):
    scenarios = 0

    def run_cpu(self, code, segments=()):
        lines = [f'0x0: {code.hex()}']
        lines.extend(f'0x{address:x}: {data.hex()}' for address, data in segments)
        completed = subprocess.run(COMMAND, input='\n'.join(lines).encode(),
                                   capture_output=True, timeout=5, check=True)
        self.assertEqual(completed.stderr, b'')
        states = json.loads(completed.stdout)
        self.assertTrue(states)
        EdgeTests.scenarios += 1
        return states

    def test_alu_boundaries_and_random_values(self):
        values = [0, 1, 2, LIMIT - 1, LIMIT, LIMIT + 1, MASK - 1, MASK]
        rng = random.Random(0x86)
        pairs = list(itertools.product(values, repeat=2))
        pairs += [(rng.getrandbits(64), rng.getrandbits(64)) for _ in range(64)]
        for function, (a, b) in itertools.product(range(4), pairs):
            with self.subTest(function=function, a=a, b=b):
                code = irmov(a, 0) + irmov(b, 3)
                code += instruction(0x60 + function, 0, 3) + b'\0'
                states = self.run_cpu(code)
                result, cc = arithmetic(function, a, b)
                self.assertEqual(len(states), 4)
                self.assertEqual(states[-1]['REG']['rbx'], result)
                self.assertEqual(states[-1]['CC'], cc)
                self.assertEqual(states[-1]['PC'], 22)
                self.assertEqual(states[-1]['STAT'], 2)

    def test_register_moves_all_pairs(self):
        for ra, rb in itertools.product(range(15), repeat=2):
            with self.subTest(ra=ra, rb=rb):
                code = irmov(MASK, ra) + instruction(0x20, ra, rb) + b'\0'
                states = self.run_cpu(code)
                self.assertEqual(states[-1]['REG'][REGISTERS[rb]], -1)
                self.assertEqual(states[-1]['CC'], {'ZF': 1, 'SF': 0, 'OF': 0})

    def test_conditions_including_overflow(self):
        # These additions/subtractions reach all six possible flag tuples.
        flag_setups = [(1, 0, 0), (1, 0, 1), (1, 1, 0),
                       (0, 1, LIMIT - 1), (1, 1, LIMIT), (0, LIMIT, LIMIT)]
        reached = set()
        for function, a, b in flag_setups:
            _, cc = arithmetic(function, a, b)
            reached.add(tuple(cc.values()))
            setup = irmov(a, 0) + irmov(b, 3) + irmov(123, 7)
            setup += instruction(0x60 + function, 0, 3)
            for fn in range(7):
                with self.subTest(cc=cc, condition=fn):
                    take = condition(fn, cc)
                    states = self.run_cpu(setup + instruction(0x20 + fn, 7, 6) + b'\0')
                    self.assertEqual(states[-1]['REG']['rsi'], 123 if take else 0)
                    self.assertEqual(states[-1]['CC'], cc)
                    target = len(setup) + 10
                    code = setup + bytes((0x70 + fn,)) + word(target) + b'\0\0'
                    states = self.run_cpu(code)
                    self.assertEqual(states[-1]['PC'], target if take else target - 1)
                    self.assertEqual(states[-1]['CC'], cc)
        self.assertEqual(len(reached), 6)

    def test_invalid_opcodes_and_function_codes(self):
        for opcode in range(256):
            icode, function = divmod(opcode, 16)
            limit = 6 if icode in (2, 7) else 3 if icode == 6 else 0
            if icode <= 11 and function <= limit:
                continue
            with self.subTest(opcode=hex(opcode)):
                states = self.run_cpu(bytes((opcode,)) + bytes(16))
                self.assertEqual(len(states), 1)
                self.assertEqual(states[0]['STAT'], 4)
                self.assertEqual(states[0]['PC'], 0)
                self.assertTrue(all(value == 0 for value in states[0]['REG'].values()))
                self.assertEqual(states[0]['CC'], {'ZF': 1, 'SF': 0, 'OF': 0})

    def test_invalid_register_encodings(self):
        for opcode, registers in itertools.product((0x20, 0x30, 0x40, 0x50,
                                                    0x60, 0xa0, 0xb0), range(256)):
            ra, rb = divmod(registers, 16)
            if opcode == 0x30:
                valid = ra == 15 and rb < 15
            elif opcode in (0xa0, 0xb0):
                valid = ra < 15 and rb == 15
            elif opcode in (0x40, 0x50):
                valid = ra < 15  # No base register is legal absolute addressing.
            else:
                valid = ra < 15 and rb < 15
            if valid:
                continue
            with self.subTest(opcode=opcode, registers=registers):
                states = self.run_cpu(bytes((opcode, registers)) + bytes(8))
                self.assertEqual(len(states), 1)
                self.assertEqual(states[0]['STAT'], 4)
                self.assertEqual(states[0]['PC'], 0)
                self.assertTrue(all(value == 0 for value in states[0]['REG'].values()))

    def test_fetch_crossing_memory_boundary(self):
        for encoded in (b'\x20\x00', irmov(1, 0), b'\x70' + word(20),
                        b'\x40\x03' + word(0), b'\xa0\x0f'):
            for remaining in range(1, len(encoded)):
                with self.subTest(encoded=encoded.hex(), remaining=remaining):
                    address = MEM_SIZE - remaining
                    states = self.run_cpu(b'\x70' + word(address),
                                          [(address, encoded[:remaining])])
                    self.assertEqual(len(states), 2)
                    self.assertEqual(states[-1]['PC'], address)
                    self.assertEqual(states[-1]['STAT'], 3)
                    self.assertEqual(states[-1]['REG'], states[0]['REG'])
                    self.assertEqual(states[-1]['CC'], states[0]['CC'])

    def test_fetch_at_and_beyond_last_byte(self):
        for address in (MEM_SIZE - 1, MEM_SIZE, MASK):
            states = self.run_cpu(b'\x70' + word(address))
            self.assertEqual(states[-1]['PC'], address)
            self.assertEqual(states[-1]['STAT'], 2 if address < MEM_SIZE else 3)
        states = self.run_cpu(b'\x70' + word(MEM_SIZE - 1), [(MEM_SIZE - 1, b'\x10')])
        self.assertEqual([s['PC'] for s in states], [MEM_SIZE - 1, MEM_SIZE, MEM_SIZE])
        self.assertEqual(states[-1]['STAT'], 3)

    def test_memory_addressing_and_little_endian(self):
        value = 0xfedcba9876543210
        for base, displacement, address in ((0x100, 3, 0x103), (0x110, -8, 0x108),
                                             (MASK, 0x109, 0x108), (8180, 4, 8184)):
            with self.subTest(base=base, displacement=displacement):
                code = irmov(base, 3) + irmov(value, 0)
                code += instruction(0x40, 0, 3) + word(displacement)
                code += instruction(0x50, 1, 3) + word(displacement) + b'\0'
                states = self.run_cpu(code)
                self.assertEqual(states[-1]['REG']['rcx'], signed(value))
                # A second, overlapping load checks byte order independently.
                code = irmov(address + 1, 3) + instruction(0x50, 0, 3) + word(0) + b'\0'
                states = self.run_cpu(code, [(address, word(value))])
                if address + 8 < MEM_SIZE:
                    self.assertEqual(states[-1]['REG']['rax'], value >> 8)
                else:
                    self.assertEqual(states[-1]['STAT'], 3)
        code = irmov(value, 0) + instruction(0x40, 0, 15) + word(0x100)
        code += instruction(0x50, 1, 15) + word(0x100) + b'\0'
        self.assertEqual(self.run_cpu(code)[-1]['REG']['rcx'], signed(value))

    def test_invalid_data_access_and_writeback(self):
        for address, opcode in itertools.product((MEM_SIZE - 7, MEM_SIZE, MASK), (0x40, 0x50)):
            with self.subTest(address=address, opcode=opcode):
                code = irmov(address, 3) + irmov(123, 0)
                code += instruction(opcode, 0, 3) + word(0) + b'\0'
                states = self.run_cpu(code)
                self.assertEqual(len(states), 3)
                self.assertEqual(states[-1]['STAT'], 3)
                self.assertEqual(states[-1]['PC'], 20)
                self.assertEqual(states[-1]['MEM'], states[-2]['MEM'])
                self.assertEqual(states[-1]['REG']['rax'], 123 if opcode == 0x40 else 0)

    def test_stack_aliasing(self):
        code = irmov(0x100, 4) + b'\xa0\x4f\xb0\x0f\0'
        states = self.run_cpu(code)
        self.assertEqual(states[1]['REG']['rsp'], 0xf8)
        self.assertEqual(states[1]['MEM']['248'], 0x100)
        self.assertEqual(states[-1]['REG']['rax'], 0x100)
        self.assertEqual(states[-1]['REG']['rsp'], 0x100)
        code = irmov(0x100, 4) + b'\xb0\x4f\0'
        self.assertEqual(self.run_cpu(code, [(0x100, word(0x1234))])[-1]['REG']['rsp'], 0x1234)

    def test_stack_faults_still_write_back(self):
        for opcode, rsp, expected_rsp in ((0xa0, 0, -8), (0xb0, MEM_SIZE, MEM_SIZE + 8),
                                           (0x90, MEM_SIZE, MEM_SIZE + 8), (0x80, 0, -8)):
            with self.subTest(opcode=opcode):
                code = irmov(rsp, 4) + irmov(123, 0)
                if opcode in (0xa0, 0xb0):
                    code += instruction(opcode, 0, 15)
                elif opcode == 0x80:
                    code += b'\x80' + word(0x100)
                else:
                    code += b'\x90'
                states = self.run_cpu(code)
                self.assertEqual(states[-1]['STAT'], 3)
                self.assertEqual(states[-1]['PC'], 20)
                self.assertEqual(states[-1]['REG']['rsp'], expected_rsp)
                self.assertEqual(states[-1]['REG']['rax'], 0 if opcode == 0xb0 else 123)
                self.assertEqual(states[-1]['MEM'], states[-2]['MEM'])
        states = self.run_cpu(irmov(MEM_SIZE, 4) + b'\xb0\x4f')
        self.assertEqual(states[-1]['REG']['rsp'], 0)
        self.assertEqual(states[-1]['STAT'], 3)

    def test_nested_calls_and_returns(self):
        code = irmov(0x200, 4) + b'\x80' + word(0x40) + b'\0'
        outer = b'\x80' + word(0x60) + b'\x90'
        states = self.run_cpu(code, [(0x40, outer), (0x60, irmov(42, 0) + b'\x90')])
        self.assertEqual([s['PC'] for s in states], [10, 0x40, 0x60, 0x6a, 0x49, 19, 19])
        self.assertEqual(states[-1]['REG']['rax'], 42)
        self.assertEqual(states[-1]['REG']['rsp'], 0x200)
        self.assertEqual(states[-1]['MEM']['504'], 19)
        self.assertEqual(states[-1]['MEM']['496'], 0x49)

    def test_self_modifying_code(self):
        code = irmov(0, 0) + instruction(0x40, 0, 15) + word(20) + b'\x10\0'
        states = self.run_cpu(code)
        self.assertEqual(len(states), 3)
        self.assertEqual(states[-1]['PC'], 20)
        self.assertEqual(states[-1]['STAT'], 2)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bin', default='./cpu')
    args, remaining = parser.parse_known_args()
    COMMAND = shlex.split(args.bin)
    if not COMMAND:
        parser.error('empty simulator command')
    try:
        unittest.main(argv=['test_edges.py'] + remaining, verbosity=2)
    finally:
        print(f'Additional scenarios executed: {EdgeTests.scenarios}')
