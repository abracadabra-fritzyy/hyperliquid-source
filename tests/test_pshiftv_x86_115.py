"""Variable-count packed shifts in the shared x86 interpreter (#115).

``tools/x86_115.py`` decoded only the imm8 packed shifts (66 0F 71/72/73
groups); the variable-count forms PSRLW/PSRLD/PSRLQ, PSRAW/PSRAD and
PSLLW/PSLLD/PSLLQ (66 0F D1/D2/D3, E1/E2, F1/F2/F3), whose count is the
low qword of the source xmm/m128, were undecodable. A count at or past
the lane width zeroes logical/left shifts and sign-fills arithmetic
right shifts.
"""
import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import x86_115  # noqa: E402


def window(raw):
    data = bytes(raw) + bytes(16)
    return lambda va, count: data[va:va + count]


def pack(lanes, size):
    return sum((lane & ((1 << (8 * size)) - 1)) << (8 * size * index)
               for index, lane in enumerate(lanes))


def step(raw, dest, count, size):
    machine = x86_115.Machine(None)
    machine.xmm[0] = pack(dest, size)
    machine.xmm[1] = count
    machine.step(x86_115.decode(window(raw), 0))
    return [(machine.xmm[0] >> (8 * size * index)) & ((1 << (8 * size)) - 1)
            for index in range(16 // size)]


class PshiftvTests(unittest.TestCase):
    def test_psrlw_by_source_count(self):
        # 66 0f d1 c1: psrlw xmm0, xmm1
        result = step([0x66, 0x0F, 0xD1, 0xC1],
                      [0x8000, 0x00F0, 1, 2, 3, 4, 5, 6], 4, 2)
        self.assertEqual(result, [0x0800, 0x000F, 0, 0, 0, 0, 0, 0])

    def test_pslld_by_source_count(self):
        # 66 0f f2 c1: pslld xmm0, xmm1
        result = step([0x66, 0x0F, 0xF2, 0xC1], [1, 2, 3, 4], 8, 4)
        self.assertEqual(result, [256, 512, 768, 1024])

    def test_psrad_sign_fills(self):
        # 66 0f e2 c1: psrad xmm0, xmm1
        result = step([0x66, 0x0F, 0xE2, 0xC1], [-16, 16, -1, 7], 2, 4)
        self.assertEqual(result, [0xFFFFFFFC, 4, 0xFFFFFFFF, 1])

    def test_oversize_count(self):
        # 66 0f f1 c1: psllw xmm0, xmm1 with count 16 zeroes every lane;
        # 66 0f e1 c1: psraw with count 100 sign-fills every lane.
        self.assertEqual(step([0x66, 0x0F, 0xF1, 0xC1],
                              [1, 2, 3, 4, 5, 6, 7, 8], 16, 2), [0] * 8)
        self.assertEqual(step([0x66, 0x0F, 0xE1, 0xC1],
                              [-1, 1, -32768, 32767, 0, -2, 2, -3], 100, 2),
                         [0xFFFF, 0, 0xFFFF, 0, 0, 0xFFFF, 0, 0xFFFF])

    def test_psllq_by_source_count(self):
        # 66 0f f3 c1: psllq xmm0, xmm1
        result = step([0x66, 0x0F, 0xF3, 0xC1], [1, 3], 63, 8)
        self.assertEqual(result, [1 << 63, 1 << 63])


if __name__ == "__main__":
    unittest.main()
