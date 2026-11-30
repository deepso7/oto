//! `.otow` v1: the flat, 64-byte-aligned weight container Oto-1 loads (layout in `SPEC.md`).
//!
//! Parsing copies every tensor out as `f32` (f16 is widened and q8 dequantized here, once), so the
//! model never borrows the file and nothing on the processing path decodes anything.

use super::sha256::sha256;

pub const MAGIC: [u8; 4] = *b"OTOW";
pub const VERSION: u32 = 1;
pub const HEADER_LEN: usize = 64;
pub const ENTRY_LEN: usize = 96;
pub const ALIGN: usize = 64;
pub const NAME_LEN: usize = 64;

pub const DTYPE_F16: u32 = 1;
pub const DTYPE_F32: u32 = 2;
/// Per-row symmetric int8 (`SPEC.md` section 2). As a file dtype it means "tensors of rank >= 2
/// are q8, the rest f16"; a q8 file may hold f16 and f32 entries too, other files no q8 entry.
pub const DTYPE_Q8: u32 = 3;

pub const FLAG_ISOLATE: u32 = 1 << 0;
pub const FLAG_ENROLLMENT: u32 = 1 << 1;

/// Quantizes a row-major tensor with `rows` rows to per-row symmetric int8, returning the
/// `rows` scales and the `data.len()` codes. Per row: `max_abs = max |x|`, `scale = max_abs /
/// 127`, `q = round_ties_even(x / scale)` clamped to `±127`. A row whose scale is 0 (all zero,
/// or so tiny the scale underflows) stores scale 0 and all-zero codes. The exporter
/// (`export_otow.py`) does exactly this in f32 numpy, so both write identical bytes.
pub fn quantize_q8(data: &[f32], rows: usize) -> (Vec<f32>, Vec<i8>) {
    assert!(rows > 0 && data.len().is_multiple_of(rows));
    assert!(data.iter().all(|v| v.is_finite()), "q8: non-finite weight");
    let cols = data.len() / rows;
    let mut scales = Vec::with_capacity(rows);
    let mut q = Vec::with_capacity(data.len());
    for row in data.chunks_exact(cols) {
        let max_abs = row.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let scale = max_abs / 127.0;
        if scale == 0.0 {
            scales.push(0.0);
            q.extend(core::iter::repeat_n(0i8, cols));
            continue;
        }
        scales.push(scale);
        q.extend(
            row.iter()
                .map(|&v| (v / scale).round_ties_even().clamp(-127.0, 127.0) as i8),
        );
    }
    (scales, q)
}

/// Bytes a payload takes before padding: `count` elements of `dtype` in `rows` rows. `None` on
/// overflow or an unknown dtype.
fn payload_len(dtype: u32, rows: usize, count: usize) -> Option<usize> {
    match dtype {
        DTYPE_F16 => count.checked_mul(2),
        DTYPE_F32 => count.checked_mul(4),
        DTYPE_Q8 => rows.checked_mul(4)?.checked_add(count),
        _ => None,
    }
}

/// Widens one payload (`raw` is exactly `payload_len` bytes) to f32, rejecting q8 scales that
/// are negative or non-finite and the code -128, which the symmetric writer never produces.
fn decode(raw: &[u8], dtype: u32, rows: usize, count: usize) -> Result<Vec<f32>, String> {
    Ok(match dtype {
        DTYPE_F16 => raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| f16_to_f32(u16::from_le_bytes(*c)))
            .collect(),
        DTYPE_F32 => raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect(),
        _ => {
            let (scales, codes) = raw.split_at(4 * rows);
            let mut data = Vec::with_capacity(count);
            for (r, (s, row)) in scales
                .as_chunks::<4>()
                .0
                .iter()
                .zip(codes.chunks_exact(count / rows))
                .enumerate()
            {
                let scale = f32::from_le_bytes(*s);
                if !scale.is_finite() || scale < 0.0 {
                    return Err(format!("row {r}: bad q8 scale {scale}"));
                }
                if row.contains(&0x80) {
                    return Err(format!("row {r}: q8 code -128"));
                }
                data.extend(row.iter().map(|&q| f32::from(q as i8) * scale));
            }
            data
        }
    })
}

/// IEEE-754 binary16 bits to f32, exact (every f16 is representable as f32).
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let man = (h & 0x3ff) as u32;
    let bits = match (exp, man) {
        (0, 0) => sign,
        (0, _) => {
            // Subnormal f16: renormalise into an f32 normal.
            let shift = man.leading_zeros() - 21; // bring the top set bit to bit 10
            let man = (man << shift) & 0x3ff;
            let exp = 127 - 15 + 1 - shift;
            sign | (exp << 23) | (man << 13)
        }
        (0x1f, 0) => sign | 0x7f80_0000,
        (0x1f, _) => sign | 0x7fc0_0000 | (man << 13),
        _ => sign | ((exp + 127 - 15) << 23) | (man << 13),
    };
    f32::from_bits(bits)
}

/// f32 to IEEE-754 binary16 bits, round to nearest, ties to even (what `numpy.float16` and
/// `torch.half` do). Used by the writer and tests; the runtime only reads.
pub fn f32_to_f16(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32;
    let man = b & 0x7f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | if man != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 0x1f {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign; // rounds to ±0
        }
        let man = man | 0x80_0000;
        let shift = (14 - e) as u32; // 24-bit mantissa down to (10 + e) bits
        let half = 1u32 << (shift - 1);
        let rest = man & ((1 << shift) - 1);
        let mut v = man >> shift;
        if rest > half || (rest == half && v & 1 == 1) {
            v += 1;
        }
        return sign | v as u16;
    }
    let mut v = ((e as u32) << 10) | (man >> 13);
    let rest = man & 0x1fff;
    if rest > 0x1000 || (rest == 0x1000 && v & 1 == 1) {
        v += 1; // may carry into the exponent, which is still correct (up to inf)
    }
    sign | v as u16
}

/// One tensor, widened (f16) or dequantized (q8) to f32.
#[derive(Clone, Debug)]
pub struct Tensor {
    pub name: String,
    pub shape: Vec<usize>,
    /// How the file stored it (`DTYPE_*`).
    pub dtype: u32,
    pub data: Vec<f32>,
}

/// A parsed, checksum-verified `.otow` file.
#[derive(Clone, Debug)]
pub struct Otow {
    pub arch_id: u32,
    pub dtype: u32,
    pub flags: u32,
    pub config: String,
    pub tensors: Vec<Tensor>,
}

fn u32_at(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}

fn u64_at(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().unwrap())
}

impl Otow {
    /// Parse and verify. Every structural rule in `SPEC.md` is checked: magic, version,
    /// alignment, bounds, SHA-256, file and entry dtypes (q8 entries only in a q8 file), rank,
    /// unique names, q8 scales and codes, and payloads that neither overlap the
    /// header/config/directory nor each other.
    pub fn parse(b: &[u8]) -> Result<Self, String> {
        if b.len() < HEADER_LEN {
            return Err(format!(
                ".otow: {} bytes is shorter than the header",
                b.len()
            ));
        }
        if b[0..4] != MAGIC {
            return Err(".otow: bad magic (expected OTOW)".into());
        }
        let version = u32_at(b, 4);
        if version != VERSION {
            return Err(format!(
                ".otow: version {version}, this build reads {VERSION}"
            ));
        }
        let arch_id = u32_at(b, 8);
        let dtype = u32_at(b, 12);
        let flags = u32_at(b, 16);
        let config_len = u32_at(b, 20) as usize;
        let num_tensors = u32_at(b, 24) as usize;
        let table_offset = u32_at(b, 28) as usize;
        if !matches!(dtype, DTYPE_F16 | DTYPE_F32 | DTYPE_Q8) {
            return Err(format!(".otow: unknown file dtype {dtype}"));
        }
        if flags & !(FLAG_ISOLATE | FLAG_ENROLLMENT) != 0 {
            return Err(format!(".otow: unknown flags {flags:#x}"));
        }
        let digest = sha256(&b[HEADER_LEN..]);
        if digest[..] != b[32..64] {
            return Err(".otow: SHA-256 mismatch (file corrupt or truncated)".into());
        }
        let config_end = HEADER_LEN
            .checked_add(config_len)
            .ok_or(".otow: config length overflows")?;
        if !table_offset.is_multiple_of(ALIGN)
            || table_offset < config_end
            || table_offset > b.len()
        {
            return Err(format!(".otow: bad table offset {table_offset}"));
        }
        let table_end = num_tensors
            .checked_mul(ENTRY_LEN)
            .and_then(|n| n.checked_add(table_offset))
            .filter(|&e| e <= b.len())
            .ok_or(".otow: tensor directory runs past the end of the file")?;
        let config = core::str::from_utf8(&b[HEADER_LEN..config_end])
            .map_err(|_| ".otow: config is not UTF-8")?
            .to_owned();
        if b[config_end..table_offset].iter().any(|&x| x != 0) {
            return Err(".otow: config padding is not zero".into());
        }

        let mut tensors: Vec<Tensor> = Vec::with_capacity(num_tensors);
        let mut spans: Vec<(usize, usize)> = Vec::with_capacity(num_tensors);
        for t in 0..num_tensors {
            let e = &b[table_offset + t * ENTRY_LEN..table_offset + (t + 1) * ENTRY_LEN];
            let name_end = e[..NAME_LEN]
                .iter()
                .position(|&c| c == 0)
                .unwrap_or(NAME_LEN);
            if name_end == 0 || e[name_end..NAME_LEN].iter().any(|&c| c != 0) {
                return Err(format!(".otow: tensor {t}: empty or badly padded name"));
            }
            let name = core::str::from_utf8(&e[..name_end])
                .map_err(|_| format!(".otow: tensor {t}: name is not UTF-8"))?
                .to_owned();
            let ndim = u32_at(e, 64) as usize;
            if !(1..=4).contains(&ndim) {
                return Err(format!(".otow: {name}: ndim {ndim} not in 1..=4"));
            }
            let dims: Vec<usize> = (0..4).map(|i| u32_at(e, 68 + 4 * i) as usize).collect();
            if dims[..ndim].contains(&0) || dims[ndim..].iter().any(|&d| d != 0) {
                return Err(format!(".otow: {name}: bad shape {dims:?} for ndim {ndim}"));
            }
            let shape = dims[..ndim].to_vec();
            let tdtype = u32_at(e, 84);
            match tdtype {
                DTYPE_F16 | DTYPE_F32 => {}
                DTYPE_Q8 if dtype == DTYPE_Q8 => {}
                DTYPE_Q8 => return Err(format!(".otow: {name}: q8 tensor in a non-q8 file")),
                _ => return Err(format!(".otow: {name}: unknown dtype {tdtype}")),
            }
            let offset = usize::try_from(u64_at(e, 88))
                .map_err(|_| format!(".otow: {name}: offset out of range"))?;
            let count = shape.iter().try_fold(1usize, |a, &d| a.checked_mul(d));
            let bytes = count.and_then(|c| payload_len(tdtype, shape[0], c));
            let end = bytes
                .and_then(|n| n.checked_add(offset))
                .filter(|&e| e <= b.len());
            let (Some(count), Some(end)) = (count, end) else {
                return Err(format!(
                    ".otow: {name}: payload runs past the end of the file"
                ));
            };
            if !offset.is_multiple_of(ALIGN) || offset < table_end {
                return Err(format!(
                    ".otow: {name}: payload offset {offset} misaligned or inside the directory"
                ));
            }
            if tensors.iter().any(|x| x.name == name) {
                return Err(format!(".otow: duplicate tensor {name}"));
            }
            if spans.iter().any(|&(s, e)| offset < e && s < end) {
                return Err(format!(".otow: {name}: payload overlaps another tensor"));
            }
            spans.push((offset, end));
            let data = decode(&b[offset..end], tdtype, shape[0], count)
                .map_err(|e| format!(".otow: {name}: {e}"))?;
            debug_assert_eq!(data.len(), count);
            if data.iter().any(|v| !v.is_finite()) {
                return Err(format!(".otow: {name}: non-finite weight"));
            }
            tensors.push(Tensor {
                name,
                shape,
                dtype: tdtype,
                data,
            });
        }
        Ok(Self {
            arch_id,
            dtype,
            flags,
            config,
            tensors,
        })
    }

    /// Removes and returns the tensor called `name`, checking its shape.
    pub fn take(&mut self, name: &str, shape: &[usize]) -> Result<Vec<f32>, String> {
        let i = self
            .tensors
            .iter()
            .position(|t| t.name == name)
            .ok_or_else(|| format!(".otow: missing tensor {name}"))?;
        let t = self.tensors.swap_remove(i);
        if t.shape != shape {
            return Err(format!(
                ".otow: {name}: shape {:?}, expected {shape:?}",
                t.shape
            ));
        }
        Ok(t.data)
    }

    /// An unsigned integer from the canonical JSON config (`"key":123`). The config is flat and
    /// written by our own exporter with `sort_keys=True, separators=(",", ":")`, so a scan is
    /// enough and keeps a JSON parser out of the wasm build.
    pub fn config_u32(&self, key: &str) -> Option<u32> {
        let pat = format!("\"{key}\":");
        let at = self.config.find(&pat)? + pat.len();
        let digits: &str = &self.config[at..];
        let end = digits
            .find(|c: char| !c.is_ascii_digit())
            .unwrap_or(digits.len());
        digits[..end].parse().ok()
    }
}

fn pad_to(out: &mut Vec<u8>, align: usize) {
    while !out.len().is_multiple_of(align) {
        out.push(0);
    }
}

/// Builds `.otow` files. Used by tests, the random benchmark models and as an executable
/// reference for the PyTorch exporter.
pub struct OtowWriter {
    arch_id: u32,
    dtype: u32,
    flags: u32,
    config: String,
    tensors: Vec<(String, Vec<usize>, u32, Vec<f32>)>,
}

impl OtowWriter {
    pub fn new(arch_id: u32, dtype: u32, flags: u32, config: &str) -> Self {
        assert!(matches!(dtype, DTYPE_F16 | DTYPE_F32 | DTYPE_Q8));
        Self {
            arch_id,
            dtype,
            flags,
            config: config.to_owned(),
            tensors: Vec::new(),
        }
    }

    /// Adds a tensor in the file's default storage: the file dtype, except that a q8 file
    /// stores tensors of rank 1 (biases, small vectors) as f16.
    pub fn add(&mut self, name: &str, shape: &[usize], data: Vec<f32>) {
        let dtype = match self.dtype {
            DTYPE_Q8 if shape.len() < 2 => DTYPE_F16,
            d => d,
        };
        self.add_as(name, shape, dtype, data);
    }

    /// Adds a tensor stored as `dtype`. q8 entries are only allowed in a q8 file (the parser
    /// enforces the same), and every q8 row must dequantize to finite values.
    pub fn add_as(&mut self, name: &str, shape: &[usize], dtype: u32, data: Vec<f32>) {
        assert!(name.len() < NAME_LEN && !name.is_empty());
        assert!((1..=4).contains(&shape.len()));
        assert!(
            shape.iter().all(|&d| d > 0 && u32::try_from(d).is_ok()),
            "{name}"
        );
        assert_eq!(shape.iter().product::<usize>(), data.len(), "{name}");
        assert!(
            matches!(dtype, DTYPE_F16 | DTYPE_F32) || (dtype == DTYPE_Q8 && self.dtype == DTYPE_Q8),
            "{name}: dtype {dtype} in a dtype {} file",
            self.dtype
        );
        self.tensors
            .push((name.to_owned(), shape.to_vec(), dtype, data));
    }

    pub fn finish(&self) -> Vec<u8> {
        let mut out = vec![0u8; HEADER_LEN];
        out.extend_from_slice(self.config.as_bytes());
        pad_to(&mut out, ALIGN);
        let table_offset = out.len();
        out.resize(table_offset + self.tensors.len() * ENTRY_LEN, 0);
        pad_to(&mut out, ALIGN);
        for (i, (name, shape, dtype, data)) in self.tensors.iter().enumerate() {
            let offset = out.len();
            match *dtype {
                DTYPE_F16 => data
                    .iter()
                    .for_each(|&v| out.extend_from_slice(&f32_to_f16(v).to_le_bytes())),
                DTYPE_F32 => data
                    .iter()
                    .for_each(|&v| out.extend_from_slice(&v.to_le_bytes())),
                _ => {
                    let (scales, q) = quantize_q8(data, shape[0]);
                    assert!(
                        scales.iter().all(|s| (s * 127.0).is_finite()),
                        "{name}: q8 row dequantizes past f32::MAX"
                    );
                    scales
                        .iter()
                        .for_each(|s| out.extend_from_slice(&s.to_le_bytes()));
                    out.extend(q.iter().map(|&v| v as u8));
                }
            }
            pad_to(&mut out, ALIGN);
            let e = &mut out[table_offset + i * ENTRY_LEN..table_offset + (i + 1) * ENTRY_LEN];
            e[..name.len()].copy_from_slice(name.as_bytes());
            e[64..68].copy_from_slice(&(shape.len() as u32).to_le_bytes());
            for (j, &d) in shape.iter().enumerate() {
                e[68 + 4 * j..72 + 4 * j].copy_from_slice(&(d as u32).to_le_bytes());
            }
            e[84..88].copy_from_slice(&dtype.to_le_bytes());
            e[88..96].copy_from_slice(&(offset as u64).to_le_bytes());
        }
        out[0..4].copy_from_slice(&MAGIC);
        out[4..8].copy_from_slice(&VERSION.to_le_bytes());
        out[8..12].copy_from_slice(&self.arch_id.to_le_bytes());
        out[12..16].copy_from_slice(&self.dtype.to_le_bytes());
        out[16..20].copy_from_slice(&self.flags.to_le_bytes());
        out[20..24].copy_from_slice(&(self.config.len() as u32).to_le_bytes());
        out[24..28].copy_from_slice(&(self.tensors.len() as u32).to_le_bytes());
        out[28..32].copy_from_slice(&(table_offset as u32).to_le_bytes());
        let digest = sha256(&out[HEADER_LEN..]);
        out[32..64].copy_from_slice(&digest);
        out
    }
}

/// Deterministic xorshift64* generator for random benchmark weights (no `rand` dependency, so
/// the wasm build can build random models too).
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }
    pub fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    /// Uniform in [-1, 1).
    pub fn uniform(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32 / (1u64 << 23) as f32) - 1.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_round_trips_every_finite_value() {
        for h in 0u16..=0xffff {
            let x = f16_to_f32(h);
            if x.is_nan() {
                assert!(f16_to_f32(f32_to_f16(x)).is_nan());
                continue;
            }
            assert_eq!(f32_to_f16(x), h, "h={h:#06x} x={x}");
        }
    }

    #[test]
    fn f16_rounds_to_nearest_even() {
        assert_eq!(f32_to_f16(1.0), 0x3c00);
        assert_eq!(f32_to_f16(65504.0), 0x7bff);
        assert_eq!(f32_to_f16(65520.0), 0x7c00); // rounds up to inf
        assert_eq!(f32_to_f16(1.0 + 1.0 / 2048.0), 0x3c00); // tie, even stays
        assert_eq!(f32_to_f16(1.0 + 3.0 / 2048.0), 0x3c02); // tie, odd rounds up
        assert_eq!(f32_to_f16(5.960_464_5e-8), 0x0001); // smallest subnormal
        assert_eq!(f32_to_f16(2.98e-8), 0x0000); // below half of it
        assert_eq!(f16_to_f32(0x0001), 5.960_464_5e-8);
        assert_eq!(f16_to_f32(0xc000), -2.0);
    }

    fn sample() -> Vec<u8> {
        let mut w = OtowWriter::new(2, DTYPE_F16, 0, r#"{"arch":"x","channels":32}"#);
        w.add("a.weight", &[3, 2], vec![0.5, -1.0, 2.0, 0.25, 0.0, 3.0]);
        w.add("a.bias", &[3], vec![1.0, 2.0, 3.0]);
        w.finish()
    }

    #[test]
    fn writer_and_parser_agree() {
        let b = sample();
        assert_eq!(b.len() % ALIGN, 0);
        let mut o = Otow::parse(&b).unwrap();
        assert_eq!(o.arch_id, 2);
        assert_eq!(o.config_u32("channels"), Some(32));
        assert_eq!(o.config_u32("missing"), None);
        assert_eq!(o.take("a.bias", &[3]).unwrap(), vec![1.0, 2.0, 3.0]);
        assert!(o.take("a.weight", &[2, 3]).is_err());
    }

    #[test]
    fn corruption_is_rejected() {
        let good = sample();
        for at in [0usize, 4, 70, good.len() - 1] {
            let mut b = good.clone();
            b[at] ^= 1;
            assert!(Otow::parse(&b).is_err(), "flip at {at} accepted");
        }
        // Crafted 64-byte header with config_len = u32::MAX and matching SHA-256 must return Err,
        // never wrap HEADER_LEN + config_len on 32-bit targets (wasm32).
        let mut crafted = vec![0u8; HEADER_LEN];
        crafted[0..4].copy_from_slice(&MAGIC);
        crafted[4..8].copy_from_slice(&VERSION.to_le_bytes());
        crafted[8..12].copy_from_slice(&1u32.to_le_bytes());
        crafted[12..16].copy_from_slice(&DTYPE_F16.to_le_bytes());
        crafted[20..24].copy_from_slice(&u32::MAX.to_le_bytes());
        crafted[28..32].copy_from_slice(&(HEADER_LEN as u32).to_le_bytes());
        let d = sha256(&crafted[HEADER_LEN..]);
        crafted[32..64].copy_from_slice(&d);
        assert!(Otow::parse(&crafted).is_err());
        assert!(Otow::parse(&good[..good.len() - 64]).is_err());
    }

    /// Re-signs `b` after a test edits it, so only the edit (not the checksum) is under test.
    fn resign(b: &mut [u8]) {
        let d = sha256(&b[HEADER_LEN..]);
        b[32..64].copy_from_slice(&d);
    }

    /// Byte offset of directory entry `i`.
    fn entry(b: &[u8], i: usize) -> usize {
        u32_at(b, 28) as usize + i * ENTRY_LEN
    }

    fn q8_sample() -> (Vec<f32>, Vec<u8>) {
        // Row 0 ordinary, row 1 all zero, row 2 extreme magnitudes, row 3 a lone tiny value.
        let w = vec![
            0.5, -1.0, 0.25, 0.126, //
            0.0, 0.0, -0.0, 0.0, //
            3.0e38, -3.0e38, 1.0e30, -1.0, //
            0.0, 1.0e-30, 0.0, 0.0,
        ];
        let mut o = OtowWriter::new(2, DTYPE_Q8, FLAG_ISOLATE, r#"{"arch":"oto1-b"}"#);
        o.add("w", &[4, 2, 2], w.clone());
        o.add("b", &[4], vec![0.1, -0.2, 0.3, 65504.0]);
        o.add_as("s", &[2, 1], DTYPE_F32, vec![1.0e-7, 7.0]);
        o.add_as("v", &[3], DTYPE_Q8, vec![-2.0, 0.0, 4.0]);
        (w, o.finish())
    }

    #[test]
    fn q8_quantizes_per_row_symmetric() {
        let (s, q) = quantize_q8(&[0.5, -1.0, 0.25, 1.0 / 254.0, 0.0, 0.0, 0.0, 0.0], 2);
        assert_eq!(s, vec![1.0 / 127.0, 0.0]);
        // 0.5 * 127 = 63.5 rounds to even (64); 0.25 * 127 = 31.75 -> 32; 0.5 -> 0 (even).
        assert_eq!(q, vec![64, -127, 32, 0, 0, 0, 0, 0]);
        // A row of subnormals whose scale underflows to 0 is stored as zeros, not inf/NaN codes.
        let (s, q) = quantize_q8(&[1.0e-44, -1.0e-44], 1);
        assert_eq!((s, q), (vec![0.0], vec![0, 0]));
    }

    #[test]
    fn q8_round_trips_with_mixed_entries() {
        let (w, b) = q8_sample();
        assert_eq!(b.len() % ALIGN, 0);
        let mut o = Otow::parse(&b).unwrap();
        assert_eq!((o.dtype, o.flags), (DTYPE_Q8, FLAG_ISOLATE));
        let dtypes: Vec<_> = o
            .tensors
            .iter()
            .map(|t| (t.name.as_str(), t.dtype))
            .collect();
        assert_eq!(
            dtypes,
            [
                ("w", DTYPE_Q8),
                ("b", DTYPE_F16),
                ("s", DTYPE_F32),
                ("v", DTYPE_Q8)
            ]
        );

        // Exact bytes of "w": 4 f32 scales, then 16 i8 codes, then zero padding.
        let off = u64_at(&b, entry(&b, 0) + 88) as usize;
        let (scales, codes) = quantize_q8(&w, 4);
        let mut want: Vec<u8> = scales.iter().flat_map(|s| s.to_le_bytes()).collect();
        want.extend(codes.iter().map(|&q| q as u8));
        assert_eq!(&b[off..off + 32], &want[..]);
        assert!(b[off + 32..off + 64].iter().all(|&x| x == 0));
        assert_eq!(u64_at(&b, entry(&b, 1) + 88) as usize, off + 64);

        let got = o.take("w", &[4, 2, 2]).unwrap();
        for (r, (row, src)) in got.chunks(4).zip(w.chunks(4)).enumerate() {
            let max_abs = src.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            for (&g, &x) in row.iter().zip(src) {
                assert!(g.is_finite());
                // Dequantization error is at most half a step (plus f32 rounding).
                assert!(
                    (g - x).abs() <= max_abs / 254.0 * 1.0001,
                    "row {r}: {g} vs {x}"
                );
            }
        }
        assert_eq!(&got[4..8], &[0.0; 4]); // the zero row is exact
        assert_eq!(got[8], 3.0e38); // the row maximum is exact up to one f32 rounding
        assert_eq!(&got[12..16], &[0.0, 1.0e-30, 0.0, 0.0]); // a lone value is its own scale
        assert_eq!(
            o.take("b", &[4]).unwrap(),
            [0.1, -0.2, 0.3, 65504.0].map(|v| f16_to_f32(f32_to_f16(v)))
        );
        assert_eq!(o.take("s", &[2, 1]).unwrap(), vec![1.0e-7, 7.0]);
        let v = o.take("v", &[3]).unwrap();
        assert_eq!(v, vec![-2.0, 0.0, 4.0]); // rank-1 q8: one element per row, exact
    }

    #[test]
    fn q8_scales_and_codes_are_validated() {
        let (_, good) = q8_sample();
        let off = u64_at(&good, entry(&good, 0) + 88) as usize;
        for bad_scale in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -1.0] {
            let mut b = good.clone();
            b[off + 4..off + 8].copy_from_slice(&bad_scale.to_le_bytes());
            resign(&mut b);
            let err = Otow::parse(&b).unwrap_err();
            assert!(err.contains("w: row 1: bad q8 scale"), "{bad_scale}: {err}");
        }
        // A finite scale whose dequantized row overflows f32 is caught as a non-finite weight.
        let mut b = good.clone();
        b[off..off + 4].copy_from_slice(&f32::MAX.to_le_bytes());
        resign(&mut b);
        assert!(Otow::parse(&b).unwrap_err().contains("non-finite"));
        // -128 is outside the symmetric range the writer produces.
        let mut b = good.clone();
        b[off + 16] = 0x80;
        resign(&mut b);
        assert!(Otow::parse(&b).unwrap_err().contains("q8 code -128"));
    }

    #[test]
    fn q8_entries_are_rejected_outside_q8_files() {
        // The same bytes with file dtype f16: the q8 entries are now invalid.
        let (_, mut b) = q8_sample();
        b[12..16].copy_from_slice(&DTYPE_F16.to_le_bytes());
        assert!(
            Otow::parse(&b)
                .unwrap_err()
                .contains("q8 tensor in a non-q8 file")
        );
        // Unknown file and entry dtypes.
        let (_, mut b) = q8_sample();
        b[12..16].copy_from_slice(&4u32.to_le_bytes());
        assert!(Otow::parse(&b).unwrap_err().contains("unknown file dtype"));
        let (_, mut b) = q8_sample();
        let e = entry(&b, 1);
        b[e + 84..e + 88].copy_from_slice(&0u32.to_le_bytes());
        resign(&mut b);
        assert!(Otow::parse(&b).unwrap_err().contains("unknown dtype 0"));
        // An f16 file still rejects q8 entries in its directory, even with a valid checksum.
        let mut b = sample();
        let e = entry(&b, 0);
        b[e + 84..e + 88].copy_from_slice(&DTYPE_Q8.to_le_bytes());
        resign(&mut b);
        assert!(Otow::parse(&b).is_err());
    }

    #[test]
    #[should_panic(expected = "dtype 3 in a dtype 1 file")]
    fn writer_rejects_q8_entries_outside_q8_files() {
        OtowWriter::new(2, DTYPE_F16, 0, "{}").add_as("w", &[2, 2], DTYPE_Q8, vec![0.0; 4]);
    }

    #[test]
    fn q8_payload_sizes_are_checked() {
        let (_, good) = q8_sample();
        let last = entry(&good, 3);
        let off = u64_at(&good, last + 88) as usize;
        // "v" [3] as q8 is 3 scales + 3 codes = 15 bytes. Growing it past the file is an error,
        // as is a truncated file.
        let mut b = good.clone();
        let rows = ((good.len() - off) / 5 + 1) as u32;
        b[last + 68..last + 72].copy_from_slice(&rows.to_le_bytes());
        resign(&mut b);
        assert!(Otow::parse(&b).unwrap_err().contains("past the end"));
        let mut b = good[..off + 8].to_vec();
        resign(&mut b);
        assert!(Otow::parse(&b).is_err());
        // Reshaping "w" [4,2,2] -> [2,2,2,2] keeps the element count but moves the scale/code
        // boundary, so the parse sees different (valid) numbers: the shape is part of the
        // layout. [16] -> [8,2] the same. Neither may read past the payload.
        for (ndim, dims) in [(4u32, [2u32, 2, 2, 2]), (2, [8, 2, 0, 0])] {
            let mut b = good.clone();
            let e = entry(&b, 0);
            b[e + 64..e + 68].copy_from_slice(&ndim.to_le_bytes());
            for (j, d) in dims.iter().enumerate() {
                b[e + 68 + 4 * j..e + 72 + 4 * j].copy_from_slice(&d.to_le_bytes());
            }
            resign(&mut b);
            if let Ok(o) = Otow::parse(&b) {
                assert_eq!(o.tensors[0].data.len(), 16);
            }
        }
    }

    #[test]
    fn q8_overflowing_shapes_are_rejected() {
        let (_, good) = q8_sample();
        for dims in [
            [u32::MAX; 4],
            [u32::MAX, u32::MAX, 1, 1],
            [u32::MAX, 1, 1, 1],
            [1, u32::MAX, u32::MAX, 2],
        ] {
            let mut b = good.clone();
            let e = entry(&b, 0);
            b[e + 64..e + 68].copy_from_slice(&4u32.to_le_bytes());
            for (j, d) in dims.iter().enumerate() {
                b[e + 68 + 4 * j..e + 72 + 4 * j].copy_from_slice(&d.to_le_bytes());
            }
            resign(&mut b);
            let err = Otow::parse(&b).unwrap_err();
            assert!(err.contains("past the end"), "{dims:?}: {err}");
        }
        // A huge offset must not wrap offset + len.
        let mut b = good.clone();
        let e = entry(&b, 0);
        b[e + 88..e + 96].copy_from_slice(&(u64::MAX - 63).to_le_bytes());
        resign(&mut b);
        assert!(Otow::parse(&b).is_err());
    }

    /// Golden q8 file shared with `tools/train/tests/test_export_q8.py`, which writes the same
    /// tensors with `export_otow.write_otow` and must get the same SHA-256: the two writers agree
    /// byte for byte (ties to even, clamping, zero and underflowing rows, f16 biases).
    fn q8_golden() -> Vec<u8> {
        let mut w = OtowWriter::new(2, DTYPE_Q8, 0, r#"{"arch":"oto1-b","channels":2}"#);
        w.add(
            "w",
            &[4, 4],
            vec![
                127.0, 63.5, -0.5, 1.5, // scale 1: ties go to even (64, -0, 2)
                0.0, -0.0, 0.0, 0.0, // zero row
                3.0e38, -1.0e-3, 1.0e-45, 2.5, // extreme magnitudes
                1.0e-44, -1.0e-44, 0.0, 1.0e-45, // scale underflows to 0
            ],
        );
        w.add("b", &[3], vec![0.1, -2.0, 1.0e-5]);
        w.add(
            "c",
            &[2, 1, 1, 3],
            vec![0.3, -0.7, 0.11, -1.0e-3, 5.0e-4, 1.0e-3],
        );
        w.finish()
    }

    const Q8_GOLDEN_SHA256: &str =
        "72933aac4750a6825956cf776f47fdb29290fea5a2756faec429e23b77c580e9";

    #[test]
    fn q8_golden_file_is_pinned() {
        let b = q8_golden();
        let hex: String = sha256(&b).iter().map(|x| format!("{x:02x}")).collect();
        println!("q8 golden: {} bytes, sha256 {hex}", b.len());
        let mut o = Otow::parse(&b).unwrap();
        assert_eq!(o.take("w", &[4, 4]).unwrap()[..4], [127.0, 64.0, 0.0, 2.0]);
        assert_eq!(hex, Q8_GOLDEN_SHA256);
    }
}
