# PP-OCR integration notices

The reduced-head preparation script and recognizer contract are adapted from
hailort-service-app by its authors. The integration into Frigate, optional SDK
process ownership, configuration, tests, and health probe were developed here.
No compiled HEFs or reference fixtures from that project are redistributed in this PR.

PaddleOCR model weights retain their upstream Apache-2.0 terms. The source archive
is provided by Hailo Model Zoo; Hailo compiler licensing is separate. The MIT notice
below applies to the adapted script, not to the weights or proprietary compiler.

MIT License

Copyright (c) 2026 The hailort-service-app authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
