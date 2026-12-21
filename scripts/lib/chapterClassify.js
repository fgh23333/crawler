/**
 * 章节练习单题（topicInfo）分类与格式转换
 * 与 new/rewrite/*.json 规范格式严格对齐，供 crawl-chapters.js 与单测复用。
 */

function classifyTopicInfo(topic, subjectName) {
  if (!topic || typeof topic !== 'object') return null;

  const id = String(topic.id || '').replace(/ /g, '');
  if (!id) return null;

  const questionStem = String(topic.topicContent || topic.title || '').replace(/ /g, '');
  const rawAnswer = String(topic.yesAnswer || topic.standardAnswer || '').replace(/ /g, '');
  const rawSelect = String(topic.topicSelect || topic.options || '');
  const rawType = Number(topic.type);

  if (rawType === 4 || rawAnswer === '正确' || rawAnswer === '错误') {
    return {
      questionStem,
      option: ['正确', '错误'],
      answer: rawAnswer,
      id,
      likeFlag: false,
      markFlag: false,
      abbreviationSubject: subjectName,
      type: 'rightWrong',
    };
  }

  if (
    rawType === 3 ||
    (!rawSelect && !(rawAnswer.length > 0 && rawAnswer.charCodeAt(0) >= 65 && rawAnswer.charCodeAt(0) <= 90))
  ) {
    return {
      questionStem,
      option: '',
      answer: rawAnswer.replace(/\|/g, '，'),
      id,
      likeFlag: false,
      markFlag: false,
      abbreviationSubject: subjectName,
      type: 'fillingBlank',
    };
  }

  const options = rawSelect.replace(/ /g, '').replace(/\./g, '').split('|');
  const qType = (rawType === 2 || rawAnswer.length > 1 || options.length !== 4)
    ? 'multipleChoice'
    : 'singleChoice';

  return {
    questionStem,
    option: options,
    answer: rawAnswer,
    id,
    likeFlag: false,
    markFlag: false,
    abbreviationSubject: subjectName,
    type: qType,
  };
}

function classifyTopicList(topics, subjectName) {
  const sc = [];
  const mc = [];
  const rw = [];
  const fb = [];
  const all = [];
  const seen = new Set();

  for (const topic of Array.isArray(topics) ? topics : []) {
    const item = classifyTopicInfo(topic, subjectName);
    if (!item || seen.has(item.id)) continue;
    seen.add(item.id);
    all.push(item);
    if (item.type === 'singleChoice') sc.push(item);
    else if (item.type === 'multipleChoice') mc.push(item);
    else if (item.type === 'rightWrong') rw.push(item);
    else fb.push(item);
  }

  return {
    subject: all,
    singleChoice: sc,
    multipleChoice: mc,
    rightWrong: rw,
    fillingBlank: fb,
  };
}

module.exports = { classifyTopicInfo, classifyTopicList };
