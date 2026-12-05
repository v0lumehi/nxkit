//! LZO1X-1 block decompression (Unreal Engine 3 `COMPRESS_LZO` chunks).

use crate::SplitError;

enum Step {
    MainLoop,
    FirstLiteralRun,
    Match(u8),
    MatchDone,
}

fn bad(msg: &str) -> SplitError {
    SplitError::Format(format!("LZO1X block: {msg}"))
}

struct Reader<'a> {
    src: &'a [u8],
    ip: usize,
}

impl<'a> Reader<'a> {
    fn byte(&mut self) -> Result<u8, SplitError> {
        let b = *self
            .src
            .get(self.ip)
            .ok_or_else(|| bad("input past the end"))?;
        self.ip += 1;
        Ok(b)
    }

    fn u16_le(&mut self) -> Result<u16, SplitError> {
        let b = self
            .src
            .get(self.ip..self.ip + 2)
            .ok_or_else(|| bad("input past the end"))?;
        self.ip += 2;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn ext_len(&mut self, base: usize, remaining: usize) -> Result<usize, SplitError> {
        let mut total = base;
        loop {
            let b = self.byte()?;
            if b != 0 {
                return total
                    .checked_add(b as usize)
                    .filter(|&v| v <= remaining)
                    .ok_or_else(|| bad("length exceeds output size"));
            }
            total = total
                .checked_add(255)
                .filter(|&v| v <= remaining)
                .ok_or_else(|| bad("length exceeds output size"))?;
        }
    }

    fn copy_literals(
        &mut self,
        out: &mut Vec<u8>,
        len: usize,
        expected: usize,
    ) -> Result<(), SplitError> {
        if out.len().checked_add(len).is_none_or(|n| n > expected) {
            return Err(bad("output longer than its size"));
        }
        let end = self
            .ip
            .checked_add(len)
            .ok_or_else(|| bad("input past the end"))?;
        let slice = self
            .src
            .get(self.ip..end)
            .ok_or_else(|| bad("literals past the end"))?;
        out.extend_from_slice(slice);
        self.ip = end;
        Ok(())
    }
}

fn copy_match(
    out: &mut Vec<u8>,
    offset: usize,
    len: usize,
    expected: usize,
) -> Result<(), SplitError> {
    if offset == 0 || offset > out.len() {
        return Err(bad("match offset outside the output"));
    }
    if out.len().checked_add(len).is_none_or(|n| n > expected) {
        return Err(bad("output longer than its size"));
    }
    let start = out.len() - offset;
    for k in 0..len {
        let b = out[start + k];
        out.push(b);
    }
    Ok(())
}

/// Decompresses one LZO1X-1 block that must expand to `expected` bytes and end with the LZO1X EOF marker.
pub fn decompress_exact(src: &[u8], expected: usize) -> Result<Vec<u8>, SplitError> {
    let mut rd = Reader { src, ip: 0 };
    let mut out = Vec::with_capacity(expected.min(src.len().saturating_mul(16)));
    let first = *src.first().ok_or_else(|| bad("empty input"))?;
    let mut step = if first > 17 {
        rd.ip = 1;
        let lit = (first - 17) as usize;
        rd.copy_literals(&mut out, lit, expected)?;
        if lit < 4 {
            Step::Match(rd.byte()?)
        } else {
            Step::FirstLiteralRun
        }
    } else {
        Step::MainLoop
    };

    loop {
        match step {
            Step::MainLoop => {
                let t = rd.byte()?;
                if t >= 16 {
                    step = Step::Match(t);
                } else {
                    let rem = expected - out.len();
                    let base = if t == 0 {
                        rd.ext_len(15, rem)?
                    } else {
                        t as usize
                    };
                    rd.copy_literals(&mut out, base + 3, expected)?;
                    step = Step::FirstLiteralRun;
                }
            }
            Step::FirstLiteralRun => {
                let t = rd.byte()?;
                if t >= 16 {
                    step = Step::Match(t);
                } else {
                    let b1 = rd.byte()? as usize;
                    let m_off = 1 + 0x0800 + ((t as usize) >> 2) + (b1 << 2);
                    copy_match(&mut out, m_off, 3, expected)?;
                    step = Step::MatchDone;
                }
            }
            Step::Match(t) if t >= 64 => {
                let b1 = rd.byte()? as usize;
                let m_off = 1 + (((t as usize) >> 2) & 7) + (b1 << 3);
                let m_len = ((t as usize) >> 5) + 1;
                copy_match(&mut out, m_off, m_len, expected)?;
                step = Step::MatchDone;
            }
            Step::Match(t) if t >= 32 => {
                let rem = expected - out.len();
                let low = (t & 31) as usize;
                let m_len = if low == 0 { rd.ext_len(31, rem)? } else { low } + 2;
                let v = rd.u16_le()? as usize;
                let m_off = 1 + (v >> 2);
                copy_match(&mut out, m_off, m_len, expected)?;
                step = Step::MatchDone;
            }
            Step::Match(t) if t >= 16 => {
                let rem = expected - out.len();
                let high = ((t as usize) & 8) << 11;
                let low = (t & 7) as usize;
                let m_len = if low == 0 { rd.ext_len(7, rem)? } else { low } + 2;
                let v = rd.u16_le()? as usize;
                let off_low = v >> 2;
                if high == 0 && off_low == 0 {
                    if m_len != 3 || rd.ip != src.len() {
                        return Err(bad("unexpected end marker"));
                    }
                    if out.len() != expected {
                        return Err(bad("output shorter than its size"));
                    }
                    return Ok(out);
                }
                let m_off = 0x4000 + high + off_low;
                copy_match(&mut out, m_off, m_len, expected)?;
                step = Step::MatchDone;
            }
            Step::Match(t) => {
                let b1 = rd.byte()? as usize;
                let m_off = 1 + ((t as usize) >> 2) + (b1 << 2);
                copy_match(&mut out, m_off, 2, expected)?;
                step = Step::MatchDone;
            }
            Step::MatchDone => {
                let trailing = src
                    .get(rd.ip.wrapping_sub(2))
                    .map(|b| (b & 3) as usize)
                    .ok_or_else(|| bad("missing match trailer"))?;
                if trailing == 0 {
                    step = Step::MainLoop;
                } else {
                    rd.copy_literals(&mut out, trailing, expected)?;
                    step = Step::Match(rd.byte()?);
                }
            }
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn literal_run_and_eof() {
        // first = 17 + 5 = 22 -> 5 literals, then first_literal_run sees EOF (0x11 0x00 0x00)
        let mut blk = vec![22];
        blk.extend_from_slice(b"hello");
        blk.extend_from_slice(&[0x11, 0x00, 0x00]);
        assert_eq!(decompress_exact(&blk, 5).unwrap(), b"hello");
    }

    #[test]
    fn empty_stream_with_eof() {
        assert_eq!(decompress_exact(&[0x11, 0x00, 0x00], 0).unwrap(), b"");
    }

    #[test]
    fn m2_overlapping_rle_match_and_trailing_literals() {
        // 4 literals "abbb": t=17+1=18 (<4) -> 'a' then Match(t):
        // Actually use t=17+4=21 ('a','b','c','d'), then M2 match off=1, len=4 with trailing=1 ('Z'):
        // M2: t = ((len-1)<<5) | (((off-1)&7)<<2) | trailing = (3<<5) | 0 | 1 = 0x61, b1 = 0
        let mut blk = vec![21];
        blk.extend_from_slice(b"abcd");
        blk.extend_from_slice(&[0x61, 0x00, b'Z', 0x11, 0x00, 0x00]);
        assert_eq!(decompress_exact(&blk, 9).unwrap(), b"abcdddddZ");
    }

    #[test]
    fn m3_extended_length_and_extended_literals() {
        // initial t=0, ext=5 -> 15+5+3 = 23 'A's, then M3 off=1, len=35 (low=0, ext=2 -> 31+2+2=35):
        // v = (off-1)<<2 | trailing(0) = 0x0000
        let mut blk = vec![0x00, 0x05];
        blk.extend_from_slice(&[b'A'; 23]);
        blk.extend_from_slice(&[0x20, 0x02, 0x00, 0x00, 0x11, 0x00, 0x00]);
        assert_eq!(decompress_exact(&blk, 58).unwrap(), vec![b'A'; 58]);
    }

    #[test]
    fn m4_far_match_and_m1_after_first_literal_run() {
        // 0x4100 bytes of 'X' + 'Y' + M1 (0x0800+1) + M4 (0x4000+0x100)
        // Start: t=0, 0x00 -> ext: 255 zeroes? Let's emit 4 literals then M3 off=1, len=0x4100:
        // 0x4100 = 16640 = 2 + 31 + 65*255 + 32 -> too long? No, easy: 65 zero bytes.
        let mut blk = vec![21, b'X', b'X', b'X', b'X'];
        // M3 off=1, len=0x4000 (16384): low=0, base=31, +2 = 33 -> rem = 16351 = 64*255 + 31
        blk.push(0x20);
        blk.extend(std::iter::repeat_n(0u8, 64));
        blk.push(31);
        blk.extend_from_slice(&[0x00, 0x00]); // off=1, trailing=0
        // Now out.len() == 4 + 16384 = 16388. MainLoop: literal run 4 bytes "PQRS" -> t=1 (1+3=4)
        blk.push(1);
        blk.extend_from_slice(b"PQRS");
        // FirstLiteralRun: M1 off = 0x0800 + 1 (t=0, b1=0) -> copies 3 bytes from out[16392 - 2049] ('X')
        blk.extend_from_slice(&[0x00, 0x00]);
        // MainLoop -> M4 off = 0x4000 + 0x0003 (v = 3<<2 = 12 = 0x0c, high=0), len = 3 (t = 16 | 1 = 0x11)
        blk.extend_from_slice(&[0x11, 0x0c, 0x00, 0x11, 0x00, 0x00]);
        let got = decompress_exact(&blk, 16398).unwrap();
        assert_eq!(&got[..16388], &vec![b'X'; 16388][..]);
        assert_eq!(&got[16388..16392], b"PQRS");
        assert_eq!(&got[16392..16398], b"XXXXXX");
    }

    #[test]
    fn rejects_wrong_size_truncated_or_garbage() {
        assert!(decompress_exact(&[], 0).is_err());
        assert!(decompress_exact(&[0x11, 0x00, 0x00], 1).is_err());
        assert!(decompress_exact(&[0x11, 0x00], 0).is_err());
        assert!(decompress_exact(&[0x11, 0x00, 0x00, 0x00], 0).is_err());
        assert!(decompress_exact(&[0x8c, 0x01, 0x02, 0x03], 10).is_err());
    }
}
