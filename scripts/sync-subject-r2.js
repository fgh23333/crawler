/**
 * 单科/多科题库校验、上传至 Cloudflare R2（question-bank）并做线上校验。
 *
 * 用法:
 *   node scripts/sync-subject-r2.js Political
 *   node scripts/sync-subject-r2.js Political MaoIntro
 */

const fs = require('fs');
const os = require('os');
const path = require('path');
const { spawnSync } = require('child_process');

const BUCKET = 'question-bank';
const API_BASE = 'https://bankapi.635262140.xyz';
const TYPES = ['singleChoice', 'multipleChoice', 'rightWrong', 'fillingBlank'];

const ROOT = path.resolve(__dirname, '..');
const REWRITE_DIR = path.join(ROOT, 'new', 'rewrite');
const CURA_DIR = path.join(ROOT, 'cura');

function sleepSync(ms) {
  Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, ms);
}

function readJsonArray(filePath) {
  if (!fs.existsSync(filePath)) {
    throw new Error(`文件不存在: ${filePath}`);
  }
  const data = JSON.parse(fs.readFileSync(filePath, 'utf-8'));
  if (!Array.isArray(data)) {
    throw new Error(`文件内容不是 JSON 数组: ${filePath}`);
  }
  return data;
}

function quoteForShell(val) {
  if (/\s/.test(val)) return `"${val.replace(/"/g, '\\"')}"`;
  return val;
}

function uploadToR2(objectKey, absPath) {
  const args = [
    'r2', 'objects', 'put', objectKey,
    '--bucket-name', BUCKET,
    '--file', quoteForShell(absPath),
    '--content-type', 'application/json',
  ];

  const maxAttempts = 3;
  for (let attempt = 1; attempt <= maxAttempts; attempt++) {
    const res = spawnSync('cf', args, { shell: true, encoding: 'utf8' });
    if (res.status === 0) {
      return;
    }
    const errText = [res.stderr, res.stdout].filter(Boolean).join('\n').trim();
    if (attempt < maxAttempts) {
      console.warn(`[R2] 上传 ${objectKey} 第 ${attempt}/${maxAttempts} 次失败，4s 后重试: ${errText.slice(0, 200)}`);
      sleepSync(4000);
    } else {
      throw new Error(`上传 ${objectKey} 连续 ${maxAttempts} 次失败 (exit=${res.status}): ${errText}`);
    }
  }
}

function validateAndCollectSubject(subject) {
  const subjectPath = path.join(REWRITE_DIR, `${subject}_subject.json`);
  const subjectArr = readJsonArray(subjectPath);

  const byType = {};
  let typeSum = 0;
  for (const t of TYPES) {
    const arr = readJsonArray(path.join(REWRITE_DIR, `${subject}_${t}.json`));
    byType[t] = arr;
    typeSum += arr.length;
  }

  if (subjectArr.length !== typeSum) {
    throw new Error(`${subject} 题量不一致: subject=${subjectArr.length}, 四题型之和=${typeSum}`);
  }

  const seenIds = new Set();
  let dupCount = 0;
  let badCount = 0;
  for (const item of subjectArr) {
    if (!item || typeof item !== 'object') {
      badCount++;
      continue;
    }
    const id = item.id === undefined || item.id === null ? '' : String(item.id).trim();
    const stem = item.questionStem === undefined || item.questionStem === null ? '' : String(item.questionStem).trim();
    const ans = item.answer === undefined || item.answer === null ? '' : String(item.answer).trim();
    if (!id || !stem || !ans) {
      badCount++;
      continue;
    }
    if (seenIds.has(id)) {
      dupCount++;
    } else {
      seenIds.add(id);
    }
  }

  if (dupCount > 0 || badCount > 0) {
    throw new Error(`${subject} 本地校验失败: dupIds=${dupCount}, emptyIdOrStemOrAnswer=${badCount}`);
  }

  if (!fs.existsSync(CURA_DIR)) {
    throw new Error(`cura 目录不存在: ${CURA_DIR}`);
  }

  const curaFiles = fs.readdirSync(CURA_DIR)
    .filter((f) => f.startsWith(`${subject}_`) && f.endsWith('.json'))
    .sort((a, b) => {
      const am = a.match(/_(\d+)\.json$/);
      const bm = b.match(/_(\d+)\.json$/);
      if (am && bm) return Number(am[1]) - Number(bm[1]);
      if (am) return -1;
      if (bm) return 1;
      return a.localeCompare(b);
    });

  if (!curaFiles.includes(`${subject}_1.json`) || !curaFiles.includes(`${subject}_residual.json`)) {
    throw new Error(`${subject} 缺少必需的 cura 文件 (${subject}_1.json 或 ${subject}_residual.json)，当前: ${curaFiles.join(', ')}`);
  }

  for (const f of curaFiles) {
    readJsonArray(path.join(CURA_DIR, f));
  }

  const curaPaperCount = curaFiles.filter((f) => new RegExp(`^${subject}_\\d+\\.json$`).test(f)).length;

  return {
    subject,
    total: subjectArr.length,
    sc: byType.singleChoice.length,
    mc: byType.multipleChoice.length,
    rw: byType.rightWrong.length,
    fb: byType.fillingBlank.length,
    curaFiles,
    curaPaperCount,
  };
}

async function main() {
  const subjects = process.argv.slice(2).map((s) => s.trim()).filter(Boolean);
  if (subjects.length === 0) {
    console.error('用法: node scripts/sync-subject-r2.js <Subject1> [Subject2 ...]');
    process.exit(1);
  }

  const infos = [];
  for (const s of subjects) {
    infos.push(validateAndCollectSubject(s));
  }

  for (const info of infos) {
    const s = info.subject;
    const rewriteKeys = ['subject', ...TYPES];
    for (const k of rewriteKeys) {
      const filename = `${s}_${k}.json`;
      const absPath = path.join(REWRITE_DIR, filename);
      console.log(`[R2] 上传 rewrite/${filename} ...`);
      uploadToR2(`rewrite/${filename}`, absPath);
    }
    for (const f of info.curaFiles) {
      const absPath = path.join(CURA_DIR, f);
      console.log(`[R2] 上传 cura/${f} ...`);
      uploadToR2(`cura/${f}`, absPath);
    }
  }

  const iso = new Date().toISOString().replace(/\.\d{3}Z$/, 'Z');
  const tmpPath = path.join(os.tmpdir(), `qb-version-${Date.now()}.json`);
  try {
    fs.writeFileSync(tmpPath, JSON.stringify({ version: iso, updated: iso }), 'utf8');
    console.log(`[R2] 上传 version.json (${iso}) ...`);
    uploadToR2('version.json', tmpPath);
  } finally {
    if (fs.existsSync(tmpPath)) {
      fs.unlinkSync(tmpPath);
    }
  }

  // 线上校验 version.json 与每科 rewrite/<Subject>_subject.json
  const vRes = await fetch(`${API_BASE}/version.json?t=${Date.now()}`);
  if (!vRes.ok) {
    throw new Error(`线上 version.json HTTP ${vRes.status}`);
  }
  const vData = JSON.parse(await vRes.text());
  if (!vData || vData.version !== iso) {
    throw new Error(`线上 version.json 不匹配: 期望 ${iso}, 实际 ${JSON.stringify(vData)}`);
  }

  for (const info of infos) {
    const sRes = await fetch(`${API_BASE}/rewrite/${info.subject}_subject.json?t=${Date.now()}`);
    if (!sRes.ok) {
      throw new Error(`线上 ${info.subject}_subject.json HTTP ${sRes.status}`);
    }
    const sData = JSON.parse(await sRes.text());
    if (!Array.isArray(sData) || sData.length !== info.total) {
      throw new Error(`线上 ${info.subject}_subject.json 题量不匹配: 期望 ${info.total}, 实际 ${Array.isArray(sData) ? sData.length : 'non-array'}`);
    }
    console.log(JSON.stringify({
      subject: info.subject,
      total: info.total,
      sc: info.sc,
      mc: info.mc,
      rw: info.rw,
      fb: info.fb,
      curaPaperCount: info.curaPaperCount,
      version: iso,
      liveVerified: true,
    }));
  }
}

main().catch((err) => {
  console.error('[R2] 失败:', err && err.message ? err.message : err);
  process.exit(1);
});
