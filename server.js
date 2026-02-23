const express = require('express');
const multer = require('multer');
const { execFile } = require('child_process');
const { promisify } = require('util');
const sharp = require('sharp');
const path = require('path');
const fs = require('fs');

const execFileAsync = promisify(execFile);

const app = express();
const upload = multer({
  dest: 'uploads/',
  limits: { fileSize: 10 * 1024 * 1024 },
});

app.use(express.static(path.join(__dirname, 'public')));

app.post('/api/mask', upload.single('image'), async (req, res) => {
  if (!req.file) {
    return res.status(400).json({ error: '이미지를 업로드해주세요.' });
  }

  const imagePath = req.file.path;
  const rotatedPath = imagePath + '_rotated.png';

  try {
    // 1) 원본 이미지 (EXIF 자동 회전)
    const originalBuffer = await sharp(imagePath).rotate().toBuffer();
    const meta = await sharp(originalBuffer).metadata();

    // 회전된 이미지를 임시 PNG로 저장 (Python 스크립트 입력용)
    await sharp(originalBuffer).png().toFile(rotatedPath);

    // 2) Python RapidOCR로 주민등록번호 탐지
    const pythonBin = path.join(__dirname, '.venv', 'bin', 'python3');
    const { stdout, stderr } = await execFileAsync(
      pythonBin,
      [path.join(__dirname, 'ocr.py'), rotatedPath],
      { timeout: 120000, maxBuffer: 10 * 1024 * 1024 }
    );

    if (stderr) {
      console.log(stderr);
    }

    const ocrResult = JSON.parse(stdout);

    if (!ocrResult.found || !ocrResult.regions || ocrResult.regions.length === 0) {
      return res.status(404).json({
        error: '주민등록번호를 찾을 수 없습니다. 이미지가 선명한지 확인해주세요.',
      });
    }

    // 3) SVG 오버레이로 마스킹
    const rects = ocrResult.regions
      .map(
        (r) =>
          `<rect x="${Math.round(Math.max(0, r.x))}" y="${Math.round(Math.max(0, r.y))}" width="${Math.round(r.w)}" height="${Math.round(r.h)}" fill="black" rx="4" ry="4"/>`
      )
      .join('\n');

    const svg = Buffer.from(
      `<svg width="${meta.width}" height="${meta.height}">${rects}</svg>`
    );

    const maskedBuffer = await sharp(originalBuffer)
      .composite([{ input: svg, top: 0, left: 0 }])
      .png()
      .toBuffer();

    res.set('Content-Type', 'image/png');
    res.send(maskedBuffer);
  } catch (err) {
    console.error('처리 오류:', err);
    if (err.killed) {
      return res.status(504).json({ error: 'OCR 처리 시간이 초과되었습니다.' });
    }
    res.status(500).json({ error: '이미지 처리 중 오류가 발생했습니다.' });
  } finally {
    fs.unlink(imagePath, () => {});
    fs.unlink(rotatedPath, () => {});
  }
});

const PORT = process.env.PORT || 3000;
app.listen(PORT, () => {
  console.log(`서버가 http://localhost:${PORT} 에서 실행 중입니다.`);
});
