// DesireeIA
// Copyright (c) 2026 Passaro Francesco Paolo
// Licensed under the MIT License - see LICENSE.

//! The tensor table of a GGUF file: how each part of a model is quantized and what it weighs.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{self, BufReader, Read, Seek, SeekFrom};
use std::path::Path;

use serde_json::{json, Value};

pub struct Tensor {
    pub name: String,
    pub shape: Vec<u64>,
    pub kind: u32,
}

/// Name, values per block and bytes per block of a tensor type.
fn kind(t: u32) -> (&'static str, u64, u64) {
    match t {
        0 => ("F32", 1, 4),
        1 => ("F16", 1, 2),
        2 => ("Q4_0", 32, 18),
        3 => ("Q4_1", 32, 20),
        6 => ("Q5_0", 32, 22),
        7 => ("Q5_1", 32, 24),
        8 => ("Q8_0", 32, 34),
        10 => ("Q2_K", 256, 84),
        11 => ("Q3_K", 256, 110),
        12 => ("Q4_K", 256, 144),
        13 => ("Q5_K", 256, 176),
        14 => ("Q6_K", 256, 210),
        16 => ("IQ2_XXS", 256, 66),
        17 => ("IQ2_XS", 256, 74),
        18 => ("IQ3_XXS", 256, 104),
        19 => ("IQ1_S", 256, 50),
        20 => ("IQ4_NL", 32, 18),
        21 => ("IQ3_S", 256, 110),
        22 => ("IQ2_S", 256, 82),
        23 => ("IQ4_XS", 256, 136),
        24 => ("I8", 1, 1),
        25 => ("I16", 1, 2),
        26 => ("I32", 1, 4),
        27 => ("I64", 1, 8),
        28 => ("F64", 1, 8),
        30 => ("BF16", 1, 2),
        _ => ("unknown", 1, 0),
    }
}

impl Tensor {
    pub fn bytes(&self) -> u64 {
        let (_, values, bytes) = kind(self.kind);
        self.shape.iter().fold(1u64, |a, n| a.saturating_mul(*n)) / values * bytes
    }
}

fn bad() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "not a readable GGUF file")
}

fn u32_(r: &mut impl Read) -> io::Result<u32> {
    let mut b = [0; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn u64_(r: &mut impl Read) -> io::Result<u64> {
    let mut b = [0; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn skip(r: &mut (impl Read + Seek), n: u64) -> io::Result<()> {
    r.seek(SeekFrom::Current(i64::try_from(n).map_err(|_| bad())?)).map(drop)
}

fn skip_value(r: &mut (impl Read + Seek), t: u32, depth: u32) -> io::Result<()> {
    let width = |t| match t {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4..=6 => Some(4),
        10..=12 => Some(8),
        _ => None,
    };
    match t {
        8 => {
            let n = u64_(r)?;
            skip(r, n)
        }
        9 if depth < 4 => {
            let (t, n) = (u32_(r)?, u64_(r)?);
            match width(t) {
                Some(w) => skip(r, n.checked_mul(w).ok_or_else(bad)?),
                None => (0..n).try_for_each(|_| skip_value(r, t, depth + 1)),
            }
        }
        _ => skip(r, width(t).ok_or_else(bad)?),
    }
}

pub fn tensors(path: &Path) -> io::Result<Vec<Tensor>> {
    let mut r = BufReader::with_capacity(1 << 16, File::open(path)?);
    let mut magic = [0; 4];
    r.read_exact(&mut magic)?;
    if &magic != b"GGUF" || u32_(&mut r)? < 2 {
        return Err(bad());
    }
    let (count, pairs) = (u64_(&mut r)?, u64_(&mut r)?);
    let name = |r: &mut BufReader<File>| -> io::Result<String> {
        let n = u64_(r)?;
        if n > 1 << 16 {
            return Err(bad());
        }
        let mut b = vec![0; n as usize];
        r.read_exact(&mut b)?;
        Ok(String::from_utf8_lossy(&b).into_owned())
    };
    for _ in 0..pairs {
        name(&mut r)?;
        let t = u32_(&mut r)?;
        skip_value(&mut r, t, 0)?;
    }
    let mut out = Vec::new();
    for _ in 0..count.min(1 << 20) {
        let name = name(&mut r)?;
        let dims = u32_(&mut r)?;
        if dims > 8 {
            return Err(bad());
        }
        let shape = (0..dims).map(|_| u64_(&mut r)).collect::<io::Result<_>>()?;
        let kind = u32_(&mut r)?;
        u64_(&mut r)?;
        out.push(Tensor { name, shape, kind });
    }
    Ok(out)
}

/// Totals per type and per role, and with `all` every tensor.
pub fn report(path: &Path, all: bool) -> io::Result<Value> {
    let list = tensors(path)?;
    let mut types: BTreeMap<&str, (u64, u64)> = BTreeMap::new();
    let mut roles: BTreeMap<(String, &str), (u64, u64)> = BTreeMap::new();
    for t in &list {
        // `blk.12.ffn_down.weight` and its sisters are one role.
        let role: Vec<&str> = t.name.split('.').filter(|p| *p != "blk" && p.parse::<u32>().is_err()).collect();
        for slot in [types.entry(kind(t.kind).0).or_default(), roles.entry((role.join("."), kind(t.kind).0)).or_default()] {
            *slot = (slot.0 + 1, slot.1 + t.bytes());
        }
    }
    let mut roles: Vec<_> = roles.into_iter().collect();
    roles.sort_by_key(|r| std::cmp::Reverse(r.1 .1));
    let mut out = json!({
        "tensors": list.len(), "bytes": list.iter().map(Tensor::bytes).sum::<u64>(),
        "types": types.iter().map(|(k, v)| json!({ "type": k, "tensors": v.0, "bytes": v.1 })).collect::<Vec<_>>(),
        "roles": roles.iter().map(|(k, v)| json!({ "role": k.0, "type": k.1, "tensors": v.0, "bytes": v.1 })).collect::<Vec<_>>(),
    });
    if all {
        out["list"] = list.iter().map(|t| json!({ "name": t.name, "type": kind(t.kind).0, "shape": t.shape, "bytes": t.bytes() })).collect();
    }
    Ok(out)
}
