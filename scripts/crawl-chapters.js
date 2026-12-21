/**
 * 章节练习全量抓取脚本：
 * 通过 /login/getSubjectName 拉取实时科目与章节列表，再用 practiceType='2' 登录轮换池
 * 对每个章节调用 /examinationInfo/getPracticeInfo（chapterId 非空，返回单题 topicInfo），
 * 使用自适应早停收齐各章题目后与现有题库按 id 无损合并并重生成 cura 试卷。
 *
 * 用法:
 *   node scripts/crawl-chapters.js Marx
 *   node scripts/crawl-chapters.js Marx Political --date=2026-12-21
 *   SUBJECT_FILTER=Marx,XiIntro node scripts/crawl-chapters.js
 */

const axios = require('axios');
const fs = require('fs');
const path = require('path');
const { mergeById } = require('./lib/merge');
const { rotateSubjects } = require('./lib/rotation');
const { createAccountPool } = require('./lib/accountPool');
const { classifyTopicList } = require('./lib/chapterClassify');

// ======================== 配置 ========================

const BASE_URL = 'http://222.73.57.153:6571';
const BRANCH_ID = '1705139277953761280';
const LOGIN_PATH = '/login/practiceLogin';
const SUBJECT_LIST_PATH = '/login/getSubjectName';
const TARGET_PATH = '/examinationInfo/getPracticeInfo';

// CVE-2026-111497 加固：禁止自动解压，不协商压缩编码
const REQ_HEADERS = {
  'Content-Type': 'application/json;charset=utf-8',
  'Accept-Encoding': 'identity',
};

const SUBJECT_ID_TO_CODE = {
  '1752935841845477392': 'XiIntro',
  '1748167277460586496': 'Marx',
  '1748168736914800651': 'MaoIntro',
  '1781216923707506688': 'Political',
  '1748168736914800640': 'CMH',
  '1776854236110258176': 'NCH',
  '1752935841845477376': 'SDH',
  '1752935841845477384': 'ORH',
  '1798740810791911424': 'CCPH',
};

const SUBJECT_ORDER = ['XiIntro', 'Marx', 'MaoIntro', 'Political', 'CMH', 'NCH', 'SDH', 'ORH', 'CCPH'];

const SMALL_SUBJECTS = new Set(['NCH', 'ORH', 'CCPH', 'SDH']);
const BIG_COUNT = [20, 15, 15, 10];
const SMALL_COUNT = [15, 15, 15, 5];

const CONCURRENCY = Number(process.env.CONCURRENCY || 4);
const MAX_CHAPTER_DRAWS = Number(process.env.MAX_CHAPTER_DRAWS || 1500);
const MIN_NO_NEW_STOP = Number(process.env.MIN_NO_NEW_STOP || 120);
const MAX_CONSECUTIVE_ERRORS = 30;
const MAX_CONSECUTIVE_BLOCKED = 100;

const ROOT = path.resolve(__dirname, '..');
const DIR = {
  oldRaw: path.join(ROOT, 'new'),
  oldRewrite: path.join(ROOT, 'new', 'rewrite'),
  merge: path.join(ROOT, 'merge'),
  cura: path.join(ROOT, 'cura'),
};

const TYPES = ['singleChoice', 'multipleChoice', 'rightWrong', 'fillingBlank'];

// ======================== CLI 参数 ========================

const argv = process.argv.slice(2);
const dateArg = argv.find((a) => a.startsWith('--date='));
const TODAY = dateArg
  ? dateArg.split('=')[1]
  : new Date(Date.now() + 8 * 3600 * 1000).toISOString().slice(0, 10);

const rotateArg = argv.find((a) => a === '--rotate' || a.startsWith('--rotate='));
const ROTATE_COUNT = rotateArg
  ? Math.max(1, Number(rotateArg.includes('=') ? rotateArg.split('=')[1] : 1) || 1)
  : 0;

const posFilters = argv.filter((a) => !a.startsWith('--')).map((s) => s.trim().toLowerCase()).filter(Boolean);
const envFilters = (process.env.SUBJECT_FILTER || '')
  .split(',')
  .map((s) => s.trim().toLowerCase())
  .filter(Boolean);
const FILTERS = posFilters.length ? posFilters : envFilters;

// ======================== 工具函数 ========================

function log(tag, msg) {
  const ts = new Date().toLocaleTimeString('zh-CN', { hour12: false });
  console.log(`[${ts}] [${tag}] ${msg}`);
}

function ensureDir(dir) {
  if (!fs.existsSync(dir)) fs.mkdirSync(dir, { recursive: true });
}

function readJson(filePath) {
  if (!fs.existsSync(filePath)) return [];
  return JSON.parse(fs.readFileSync(filePath, 'utf-8'));
}

function writeJson(filePath, data) {
  fs.writeFileSync(filePath, JSON.stringify(data, null, 2), 'utf-8');
}

// ======================== 上游请求 ========================

async function login(studentNum) {
  const body = JSON.stringify({
    branchId: BRANCH_ID,
    studentNum,
    practiceType: '2',
    password: studentNum,
  });
  const res = await axios.post(BASE_URL + LOGIN_PATH, body, {
    headers: REQ_HEADERS,
    timeout: 15000,
    decompress: false,
  });
  const bodyJson = res.data;
  if (!bodyJson || String(bodyJson.code) !== '200' || !bodyJson.data || !bodyJson.data.studentInfo) {
    throw new Error(`登录失败: ${bodyJson && bodyJson.msg}`);
  }
  return bodyJson.data.studentInfo.id;
}

// 快速预热：大数组账号池默认随机抽样 80 个候选，避免预热阶段扫完上千账号
function trimStudentPoolForFastWarmup() {
  if (process.env.FULL_WARMUP === '1' || !process.env.STUDENT_NUMS) return;
  try {
    const parsed = JSON.parse(process.env.STUDENT_NUMS);
    if (Array.isArray(parsed) && parsed.length > 100) {
      const copy = [...parsed];
      for (let i = copy.length - 1; i > 0; i--) {
        const j = Math.floor(Math.random() * (i + 1));
        [copy[i], copy[j]] = [copy[j], copy[i]];
      }
      process.env.STUDENT_NUMS = JSON.stringify(copy.slice(0, 80));
      log('Login', `账号池快速预热：从 ${parsed.length} 个候选中随机抽样 80 个`);
    }
  } catch { /* 非数组或非法 JSON 交由 accountPool 处理 */ }
}

trimStudentPoolForFastWarmup();
const accountPool = createAccountPool({ login });
const { nextStudentNum, getSid, refreshSid } = accountPool;

async function fetchSubjectList() {
  const res = await axios.post(
    BASE_URL + SUBJECT_LIST_PATH,
    JSON.stringify({ branchId: BRANCH_ID }),
    { headers: REQ_HEADERS, timeout: 15000, decompress: false }
  );
  if (!res.data || String(res.data.code) !== '200' || !Array.isArray(res.data.data)) {
    throw new Error(`获取科目列表失败: ${res.data && res.data.msg}`);
  }
  return res.data.data;
}

async function fetchOneTopic(subjectId, chapterId) {
  const studentNum = nextStudentNum();
  let sid = await getSid(studentNum);
  const send = (studentId) => axios.post(
    BASE_URL + TARGET_PATH,
    JSON.stringify({ branchId: BRANCH_ID, chapterId, studentId, subjectId }),
    { headers: REQ_HEADERS, timeout: 15000, decompress: false }
  );

  let res = await send(sid);
  let body = res.data;
  const code = body && String(body.code);
  const msg = body && body.msg ? String(body.msg) : '';

  if (code !== '200' && (code === '401' || /登录|过期|未登录|失效|超时/.test(msg))) {
    sid = await refreshSid(studentNum);
    res = await send(sid);
    body = res.data;
  }

  if (!body || String(body.code) !== '200') {
    throw new Error(`请求异常: code=${body && body.code}, msg=${body && body.msg}`);
  }
  if (Number(body.data && body.data.isPractice) === 2) {
    return { blocked: true, topic: null };
  }
  return { blocked: false, topic: body.data && body.data.topicInfo ? body.data.topicInfo : null };
}

// ======================== 单章节自适应抓取 ========================

async function crawlChapter(subjectCode, subjectId, chapter, oldIdSet) {
  const chapterSeen = new Map();
  let draws = 0;
  let consecutiveNoNew = 0;
  let consecutiveErrors = 0;
  let consecutiveBlocked = 0;
  let newVsOld = 0;
  let stopReason = '';

  const noNewLimitOf = () => Math.max(MIN_NO_NEW_STOP, Math.ceil(chapterSeen.size * 2.2));

  const shouldStop = () => {
    if (stopReason) return true;
    if (draws >= MAX_CHAPTER_DRAWS) {
      stopReason = `max_draws(${MAX_CHAPTER_DRAWS})`;
      return true;
    }
    const noNewLimit = noNewLimitOf();
    if (chapterSeen.size === 0 && consecutiveNoNew >= 30) {
      stopReason = `empty_chapter(no_new=${consecutiveNoNew})`;
      return true;
    }
    if (chapterSeen.size > 0 && consecutiveNoNew >= noNewLimit) {
      stopReason = `converged(no_new=${consecutiveNoNew}>=${noNewLimit})`;
      return true;
    }
    if (consecutiveErrors >= MAX_CONSECUTIVE_ERRORS) {
      stopReason = `aborted_errors(${consecutiveErrors})`;
      return true;
    }
    if (consecutiveBlocked >= MAX_CONSECUTIVE_BLOCKED) {
      stopReason = `aborted_blocked(${consecutiveBlocked})`;
      return true;
    }
    return false;
  };

  async function worker() {
    while (!shouldStop()) {
      const myDraw = ++draws;
      try {
        const { blocked, topic } = await fetchOneTopic(subjectId, chapter.value);
        if (blocked) {
          consecutiveBlocked++;
          continue;
        }
        consecutiveBlocked = 0;
        consecutiveErrors = 0;
        if (!topic || !topic.id) {
          consecutiveNoNew++;
        } else {
          const id = String(topic.id).replace(/ /g, '');
          if (!chapterSeen.has(id)) {
            chapterSeen.set(id, topic);
            consecutiveNoNew = 0;
            if (!oldIdSet.has(id)) newVsOld++;
          } else {
            consecutiveNoNew++;
          }
        }
      } catch {
        consecutiveErrors++;
      }
      if (myDraw % 100 === 0) {
        log('Progress', `${subjectCode} / ${String(chapter.label).trim()}: draws=${myDraw}, unique=${chapterSeen.size}, newVsOld=${newVsOld}, noNew=${consecutiveNoNew}/${noNewLimitOf()}`);
      }
    }
  }

  const workers = [];
  for (let i = 0; i < CONCURRENCY; i++) {
    workers.push(worker());
  }
  await Promise.all(workers);

  log('Chapter', `${subjectCode} / ${String(chapter.label).trim()}: draws=${draws}, unique=${chapterSeen.size}, newVsOld=${newVsOld}, stop=${stopReason}`);
  return chapterSeen;
}

// ======================== 单科目组卷 ========================

function regenerateCura(subjectCode, mergedByType) {
  ensureDir(DIR.cura);
  const count = SMALL_SUBJECTS.has(subjectCode) ? SMALL_COUNT : BIG_COUNT;
  const sc = mergedByType.singleChoice || [];
  const mc = mergedByType.multipleChoice || [];
  const rw = mergedByType.rightWrong || [];
  const fb = mergedByType.fillingBlank || [];

  if (sc.length === 0 && mc.length === 0 && rw.length === 0) {
    log('Cura', `${subjectCode}: 无题目数据，跳过`);
    return 0;
  }

  const numPapers = Math.min(
    Math.floor(sc.length / count[0]),
    Math.floor(mc.length / count[1]),
    Math.floor(rw.length / count[2])
  );
  if (numPapers === 0) {
    log('Cura', `${subjectCode}: 题目不足一套卷，跳过`);
    return 0;
  }

  for (const name of fs.readdirSync(DIR.cura)) {
    if (name.startsWith(`${subjectCode}_`) && name.endsWith('.json')) {
      fs.unlinkSync(path.join(DIR.cura, name));
    }
  }

  let fbOffset = 0;
  const hasFb = fb.length > 0;
  for (let i = 0; i < numPapers; i++) {
    const paper = [];
    paper.push(...sc.slice(i * count[0], (i + 1) * count[0]));
    paper.push(...mc.slice(i * count[1], (i + 1) * count[1]));
    paper.push(...rw.slice(i * count[2], (i + 1) * count[2]));
    if (hasFb) {
      const fbEnd = fbOffset + count[3];
      if (fbEnd <= fb.length) {
        paper.push(...fb.slice(fbOffset, fbEnd));
        fbOffset = fbEnd;
      } else {
        paper.push(...fb.slice(fbOffset));
        fbOffset = fb.length;
      }
    }
    writeJson(path.join(DIR.cura, `${subjectCode}_${i + 1}.json`), paper);
  }

  const residual = [];
  residual.push(...sc.slice(numPapers * count[0]));
  residual.push(...mc.slice(numPapers * count[1]));
  residual.push(...rw.slice(numPapers * count[2]));
  if (hasFb && fbOffset < fb.length) {
    residual.push(...fb.slice(fbOffset));
  }
  writeJson(path.join(DIR.cura, `${subjectCode}_residual.json`), residual);

  log('Cura', `${subjectCode}: 生成 ${numPapers} 套卷 (每套: 单选${count[0]} 多选${count[1]} 判断${count[2]} 填空${hasFb ? count[3] : 0})`);
  return numPapers;
}

function mergeAndSaveSubject(code, topicsArray, today) {
  const oldData = {
    subject: readJson(path.join(DIR.oldRewrite, `${code}_subject.json`)),
    singleChoice: readJson(path.join(DIR.oldRewrite, `${code}_singleChoice.json`)),
    multipleChoice: readJson(path.join(DIR.oldRewrite, `${code}_multipleChoice.json`)),
    rightWrong: readJson(path.join(DIR.oldRewrite, `${code}_rightWrong.json`)),
    fillingBlank: readJson(path.join(DIR.oldRewrite, `${code}_fillingBlank.json`)),
  };

  const classified = classifyTopicList(topicsArray, code);
  // 不传 countMap，确保旧题的 appearCount 与 collectedAt 原样保留；打标章节练习渠道 'chapter'
  const mergedResult = {};
  const addedByType = {};
  for (const type of TYPES) {
    const { merged, added } = mergeById(oldData[type], classified[type], { today, source: 'chapter' });
    mergedResult[type] = merged;
    addedByType[type] = added;
  }

  const { merged: mergedSubBase } = mergeById(oldData.subject, classified.subject, { today, source: 'chapter' });
  // 保证 subject 为 4 个分题型文件的严格并集，杜绝任何漏题漂移
  const subSeen = new Set(mergedSubBase.map((q) => String(q.id)));
  const mergedSubject = [...mergedSubBase];
  for (const type of TYPES) {
    for (const item of mergedResult[type]) {
      const key = String(item.id);
      if (!subSeen.has(key)) {
        subSeen.add(key);
        mergedSubject.push(item);
      }
    }
  }
  mergedResult.subject = mergedSubject;

  for (const key of [...TYPES, 'subject']) {
    writeJson(path.join(DIR.merge, `${code}_${key}.json`), mergedResult[key]);
    writeJson(path.join(DIR.oldRewrite, `${code}_${key}.json`), mergedResult[key]);
  }
  writeJson(path.join(DIR.oldRaw, `${code}.json`), mergedResult.subject);

  return {
    oldTotal: oldData.subject.length,
    addedTotal: mergedSubject.length - oldData.subject.length,
    newTotal: mergedSubject.length,
    addedByType,
    mergedResult,
  };
}

// ======================== 主流程 ========================

async function main() {
  log('Start', `章节练习抓取启动 | date=${TODAY} | concurrency=${CONCURRENCY} | maxDraws=${MAX_CHAPTER_DRAWS} | minNoNew=${MIN_NO_NEW_STOP}`);

  const allSubjects = await fetchSubjectList();
  let targetSubjects = allSubjects
    .map((s) => ({ ...s, code: SUBJECT_ID_TO_CODE[s.value] }))
    .filter((s) => s.code)
    .sort((a, b) => SUBJECT_ORDER.indexOf(a.code) - SUBJECT_ORDER.indexOf(b.code))
    .filter((s) => FILTERS.length === 0 || FILTERS.includes(s.code.toLowerCase()));

  if (FILTERS.length === 0 && ROTATE_COUNT > 0) {
    targetSubjects = rotateSubjects(targetSubjects, TODAY).slice(0, ROTATE_COUNT);
    log('Rotate', `按日期 ${TODAY} 轮转选取 ${targetSubjects.length} 科: ${targetSubjects.map((s) => s.code).join(', ')}`);
  }

  if (targetSubjects.length === 0) {
    console.error(`未匹配到目标科目: ${FILTERS.join(', ')}`);
    process.exit(1);
  }

  await accountPool.warmup((m) => log('Login', m));

  ensureDir(DIR.merge);
  ensureDir(DIR.oldRewrite);
  ensureDir(DIR.oldRaw);

  for (const subject of targetSubjects) {
    const code = subject.code;
    const chapters = Array.isArray(subject.children) ? subject.children : [];
    log('Subject', `开始抓取 ${code}（${subject.label}），共 ${chapters.length} 章`);

    const initialSub = readJson(path.join(DIR.oldRewrite, `${code}_subject.json`));
    let oldIdSet = new Set(initialSub.map((q) => String(q.id)));

    const subjectTopics = new Map();
    let lastMergedResult = null;
    for (const ch of chapters) {
      const chMap = await crawlChapter(code, subject.value, ch, oldIdSet);
      for (const [id, topic] of chMap.entries()) {
        if (!subjectTopics.has(id)) subjectTopics.set(id, topic);
      }
      // 每完成一章立即合并落盘作为检查点
      const saved = mergeAndSaveSubject(code, [...chMap.values()], TODAY);
      lastMergedResult = saved.mergedResult;
      oldIdSet = new Set(saved.mergedResult.subject.map((q) => String(q.id)));
      log(
        'Checkpoint',
        `${code} / ${String(ch.label).trim()}: 已落盘 ${saved.oldTotal} → ${saved.newTotal} (+${saved.addedTotal}) ` +
        `(单选+${saved.addedByType.singleChoice} 多选+${saved.addedByType.multipleChoice} 判断+${saved.addedByType.rightWrong} 填空+${saved.addedByType.fillingBlank})`
      );
    }

    const totalClassified = classifyTopicList([...subjectTopics.values()], code);
    log('Classify', `${code}: 本次章节共捕获唯一 ${totalClassified.subject.length} 题 (单选${totalClassified.singleChoice.length} 多选${totalClassified.multipleChoice.length} 判断${totalClassified.rightWrong.length} 填空${totalClassified.fillingBlank.length})`);

    if (lastMergedResult) {
      log('Merge', `${code}: ${initialSub.length} 旧 + ${lastMergedResult.subject.length - initialSub.length} 新 = ${lastMergedResult.subject.length} 合计`);
      regenerateCura(code, lastMergedResult);
    }
  }

  log('Done', '章节练习抓取与合并完成！');
}

main().catch((err) => {
  console.error('执行失败:', err);
  process.exit(1);
});
