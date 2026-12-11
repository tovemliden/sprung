//! sprung command-line tool.
//!
//! ```text
//! sprung eval   <in.y4m> [--qp 22,27,32,37] [--frames N]   bitrate / PSNR / speed table
//! sprung encode <in.y4m> <out.sprs> [--qp N] [--frames N]
//! sprung decode <in.sprs> <out.y4m>
//! ```
//!
//! `.sprs` is a trivial test container: "SPRS", fps num/den (u32 le), then
//! per frame a u32 le length and the packet.

use sprung::y4m::{self, Y4mReader};
use sprung::{Decoder, Encoder, EncoderConfig, Frame, mse_to_psnr};
use std::error::Error;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::time::Instant;

type Res<T> = Result<T, Box<dyn Error>>;

struct Args {
    pos: Vec<String>,
    qps: Vec<u8>,
    frames: usize,
}

fn parse_args(raw: &[String]) -> Res<Args> {
    let mut a = Args {
        pos: vec![],
        qps: vec![22, 27, 32, 37],
        frames: usize::MAX,
    };
    let mut it = raw.iter();
    while let Some(s) = it.next() {
        match s.as_str() {
            "--qp" => {
                let v = it.next().ok_or("--qp needs a value")?;
                a.qps = v.split(',').map(|q| q.parse()).collect::<Result<_, _>>()?;
            }
            "--frames" => a.frames = it.next().ok_or("--frames needs a value")?.parse()?,
            _ => a.pos.push(s.clone()),
        }
    }
    Ok(a)
}

fn read_y4m(path: &str, max: usize) -> Res<(Vec<Frame>, u32, u32)> {
    let mut r = Y4mReader::new(BufReader::new(File::open(path)?))?;
    let mut frames = Vec::new();
    while frames.len() < max {
        let Some(buf) = r.next_frame()? else { break };
        frames.push(Frame::from_i420(r.width, r.height, &buf));
    }
    Ok((frames, r.fps_num, r.fps_den))
}

fn plane_sse(a: &[u8], b: &[u8]) -> u64 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| (x as i64 - y as i64).pow(2) as u64)
        .sum()
}

fn eval(a: &Args) -> Res<()> {
    let path = a.pos.first().ok_or("eval needs an input .y4m")?;
    let (frames, _, _) = read_y4m(path, a.frames)?;
    let f0 = frames.first().ok_or("no frames")?;
    let luma = f0.width * f0.height;
    let name = std::path::Path::new(path)
        .file_stem()
        .unwrap()
        .to_string_lossy();
    println!("| clip | qp | kbit/s @30fps | PSNR-Y dB | PSNR-YUV dB | encode fps | decode fps |");
    println!("|---|---:|---:|---:|---:|---:|---:|");
    for &qp in &a.qps {
        let mut enc = Encoder::new(EncoderConfig {
            qp,
            ..Default::default()
        });
        let mut dec = Decoder::new();
        let (mut bytes, mut sse_y, mut sse_all) = (0usize, 0u64, 0u64);
        let (mut t_enc, mut t_dec) = (0f64, 0f64);
        for f in &frames {
            let t = Instant::now();
            let pkt = enc.encode(f);
            t_enc += t.elapsed().as_secs_f64();
            let t = Instant::now();
            let out = dec.decode(&pkt)?;
            t_dec += t.elapsed().as_secs_f64();
            if &out != enc.recon().unwrap() {
                return Err("decoder output differs from encoder reconstruction".into());
            }
            bytes += pkt.len();
            let (src, rec) = (f.to_i420(), out.to_i420());
            sse_y += plane_sse(&src[..luma], &rec[..luma]);
            sse_all += plane_sse(&src, &rec);
        }
        let n = frames.len() as f64;
        let total = Frame::i420_len(f0.width, f0.height) as f64;
        println!(
            "| {name} | {qp} | {:.0} | {:.2} | {:.2} | {:.0} | {:.0} |",
            bytes as f64 * 8.0 * 30.0 / n / 1000.0,
            mse_to_psnr(sse_y as f64 / (luma as f64 * n)),
            mse_to_psnr(sse_all as f64 / (total * n)),
            n / t_enc,
            n / t_dec,
        );
    }
    Ok(())
}

fn encode(a: &Args) -> Res<()> {
    let [input, output] = &a.pos[..] else {
        return Err("encode <in.y4m> <out.sprs>".into());
    };
    let (frames, num, den) = read_y4m(input, a.frames)?;
    let mut enc = Encoder::new(EncoderConfig {
        qp: a.qps[0],
        ..Default::default()
    });
    let mut w = BufWriter::new(File::create(output)?);
    w.write_all(b"SPRS")?;
    w.write_all(&num.to_le_bytes())?;
    w.write_all(&den.to_le_bytes())?;
    for f in &frames {
        let pkt = enc.encode(f);
        w.write_all(&(pkt.len() as u32).to_le_bytes())?;
        w.write_all(&pkt)?;
    }
    Ok(())
}

fn decode(a: &Args) -> Res<()> {
    let [input, output] = &a.pos[..] else {
        return Err("decode <in.sprs> <out.y4m>".into());
    };
    let mut data = Vec::new();
    File::open(input)?.read_to_end(&mut data)?;
    if data.len() < 12 || &data[..4] != b"SPRS" {
        return Err("not a .sprs file".into());
    }
    let num = u32::from_le_bytes(data[4..8].try_into()?);
    let den = u32::from_le_bytes(data[8..12].try_into()?);
    let mut pos = 12;
    let mut dec = Decoder::new();
    let mut w = BufWriter::new(File::create(output)?);
    let mut first = true;
    while pos + 4 <= data.len() {
        let len = u32::from_le_bytes(data[pos..pos + 4].try_into()?) as usize;
        pos += 4;
        let pkt = data.get(pos..pos + len).ok_or("truncated .sprs")?;
        pos += len;
        let f = dec.decode(pkt)?;
        if first {
            y4m::write_header(&mut w, f.width, f.height, num, den)?;
            first = false;
        }
        y4m::write_frame(&mut w, &f.to_i420())?;
    }
    Ok(())
}

fn main() {
    let raw: Vec<String> = std::env::args().skip(1).collect();
    let usage = "usage: sprung eval|encode|decode ... (see source header)";
    let result = match raw.first().map(String::as_str) {
        Some(cmd @ ("eval" | "encode" | "decode")) => {
            parse_args(&raw[1..]).and_then(|a| match cmd {
                "eval" => eval(&a),
                "encode" => encode(&a),
                _ => decode(&a),
            })
        }
        _ => Err(usage.into()),
    };
    if let Err(e) = result {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
