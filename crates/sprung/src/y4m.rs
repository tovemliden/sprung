//! Minimal YUV4MPEG2 (4:2:0, 8-bit) reader and writer.

use std::io::{self, BufRead, Write};

pub struct Y4mReader<R> {
    r: R,
    pub width: usize,
    pub height: usize,
    pub fps_num: u32,
    pub fps_den: u32,
}

fn bad(msg: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.to_string())
}

fn read_line<R: BufRead>(r: &mut R) -> io::Result<Option<String>> {
    let mut buf = Vec::new();
    let n = r.read_until(b'\n', &mut buf)?;
    if n == 0 {
        return Ok(None);
    }
    if buf.last() == Some(&b'\n') {
        buf.pop();
    }
    String::from_utf8(buf)
        .map(Some)
        .map_err(|_| bad("non-UTF-8 y4m header"))
}

impl<R: BufRead> Y4mReader<R> {
    pub fn new(mut r: R) -> io::Result<Self> {
        let line = read_line(&mut r)?.ok_or_else(|| bad("empty y4m"))?;
        let mut it = line.split(' ');
        if it.next() != Some("YUV4MPEG2") {
            return Err(bad("not a YUV4MPEG2 file"));
        }
        let (mut w, mut h, mut num, mut den) = (0, 0, 30, 1);
        for tok in it {
            let (k, v) = tok.split_at(1.min(tok.len()));
            match k {
                "W" => w = v.parse().map_err(|_| bad("bad W"))?,
                "H" => h = v.parse().map_err(|_| bad("bad H"))?,
                "F" => {
                    let (a, b) = v.split_once(':').ok_or_else(|| bad("bad F"))?;
                    num = a.parse().map_err(|_| bad("bad F"))?;
                    den = b.parse().map_err(|_| bad("bad F"))?;
                }
                "C" if !v.starts_with("420") => {
                    return Err(bad("only 4:2:0 8-bit y4m is supported"));
                }
                _ => {}
            }
        }
        if w == 0 || h == 0 {
            return Err(bad("missing W/H"));
        }
        Ok(Y4mReader {
            r,
            width: w,
            height: h,
            fps_num: num,
            fps_den: den,
        })
    }

    /// Next frame as packed I420, or `None` at end of file.
    pub fn next_frame(&mut self) -> io::Result<Option<Vec<u8>>> {
        let Some(line) = read_line(&mut self.r)? else {
            return Ok(None);
        };
        if !line.starts_with("FRAME") {
            return Err(bad("expected FRAME"));
        }
        let mut buf = vec![0u8; crate::Frame::i420_len(self.width, self.height)];
        self.r.read_exact(&mut buf)?;
        Ok(Some(buf))
    }
}

pub fn write_header<W: Write>(
    w: &mut W,
    width: usize,
    height: usize,
    num: u32,
    den: u32,
) -> io::Result<()> {
    writeln!(
        w,
        "YUV4MPEG2 W{width} H{height} F{num}:{den} Ip A1:1 C420jpeg"
    )
}

pub fn write_frame<W: Write>(w: &mut W, i420: &[u8]) -> io::Result<()> {
    w.write_all(b"FRAME\n")?;
    w.write_all(i420)
}
