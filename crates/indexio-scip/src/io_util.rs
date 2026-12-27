use std::io::{self, BufRead, Read};

pub(crate) struct BoundedReader<R> {
    inner: R,
    limit: u64,
    read: u64,
    pub exceeded: bool,
}

impl<R> BoundedReader<R> {
    pub fn new(inner: R, limit: u64) -> Self {
        Self {
            inner,
            limit,
            read: 0,
            exceeded: false,
        }
    }
}

impl<R: Read> Read for BoundedReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        if self.read >= self.limit {
            let mut probe = [0u8; 1];
            let n = self.inner.read(&mut probe)?;
            if n == 0 {
                return Ok(0);
            }
            self.exceeded = true;
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "input exceeded byte limit",
            ));
        }
        let remaining = (self.limit - self.read) as usize;
        let max_take = remaining.min(buf.len());
        let n = self.inner.read(&mut buf[..max_take])?;
        self.read += n as u64;
        Ok(n)
    }
}

pub(crate) enum LineOutcome {
    Eof,
    Complete,
    TooLong,
}

/// Reads one line (excluding `\n` and optional trailing `\r`) without ever
/// buffering more than `max_bytes` bytes, even when a line is arbitrarily long.
/// Lines longer than `max_bytes` are drained up to `\n` and reported `TooLong`.
pub(crate) fn read_line_bounded<R: BufRead>(
    reader: &mut R,
    buf: &mut Vec<u8>,
    max_bytes: usize,
) -> io::Result<LineOutcome> {
    buf.clear();
    loop {
        let available = reader.fill_buf()?;
        if available.is_empty() {
            if buf.is_empty() {
                return Ok(LineOutcome::Eof);
            }
            if buf.last() == Some(&b'\r') {
                buf.pop();
            }
            return Ok(LineOutcome::Complete);
        }
        match available.iter().position(|&b| b == b'\n') {
            Some(nl_idx) => {
                let seg = &available[..nl_idx];
                if buf.len() + seg.len() > max_bytes {
                    reader.consume(nl_idx + 1);
                    return Ok(LineOutcome::TooLong);
                }
                buf.extend_from_slice(seg);
                reader.consume(nl_idx + 1);
                if buf.last() == Some(&b'\r') {
                    buf.pop();
                }
                return Ok(LineOutcome::Complete);
            }
            None => {
                if buf.len() + available.len() > max_bytes {
                    let keep = max_bytes.saturating_sub(buf.len()).min(available.len());
                    buf.extend_from_slice(&available[..keep]);
                    let avail_len = available.len();
                    reader.consume(avail_len);
                    // Drain remainder of this line in fixed-size borrows.
                    loop {
                        let rest = reader.fill_buf()?;
                        if rest.is_empty() {
                            return Ok(LineOutcome::TooLong);
                        }
                        match rest.iter().position(|&b| b == b'\n') {
                            Some(idx) => {
                                reader.consume(idx + 1);
                                return Ok(LineOutcome::TooLong);
                            }
                            None => {
                                let n = rest.len();
                                reader.consume(n);
                            }
                        }
                    }
                }
                buf.extend_from_slice(available);
                let n = available.len();
                reader.consume(n);
            }
        }
    }
}
