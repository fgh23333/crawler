const assert = require('assert');
const { classifyTopicInfo, classifyTopicList } = require('../lib/chapterClassify');

// 1. 单选 (type=1)
{
  const res = classifyTopicInfo({
    id: '101 ',
    topicContent: '马克思主义哲学认为世界的本质是 ',
    type: 1,
    topicSelect: '选项A.|选项B|选项 C|选项D',
    yesAnswer: 'D',
  }, 'Marx');
  assert.strictEqual(res.id, '101');
  assert.strictEqual(res.type, 'singleChoice');
  assert.strictEqual(res.answer, 'D');
  assert.deepStrictEqual(res.option, ['选项A', '选项B', '选项C', '选项D']);
  assert.strictEqual(res.abbreviationSubject, 'Marx');
  assert.strictEqual(res.likeFlag, false);
  assert.strictEqual(res.markFlag, false);
}

// 2. 多选 (type=2)
{
  const res = classifyTopicInfo({
    id: '102',
    topicContent: '下列属于意识能动性的是',
    type: 2,
    topicSelect: 'A1|B1|C1|D1',
    yesAnswer: 'ABCD',
  }, 'Marx');
  assert.strictEqual(res.type, 'multipleChoice');
  assert.strictEqual(res.answer, 'ABCD');
  assert.deepStrictEqual(res.option, ['A1', 'B1', 'C1', 'D1']);
}

// 3. 填空 (type=3)，包含大写英文答案与多空 '|' 转 '，'
{
  const gdp = classifyTopicInfo({
    id: '103',
    topicContent: '衡量经济总量的指标是____。',
    type: 3,
    yesAnswer: 'GDP',
  }, 'Marx');
  assert.strictEqual(gdp.type, 'fillingBlank');
  assert.strictEqual(gdp.option, '');
  assert.strictEqual(gdp.answer, 'GDP');

  const multi = classifyTopicInfo({
    id: '104',
    topicContent: '____和____。',
    type: 3,
    yesAnswer: '生产力|生产关系',
  }, 'Marx');
  assert.strictEqual(multi.type, 'fillingBlank');
  assert.strictEqual(multi.answer, '生产力，生产关系');
}

// 4. 判断 (type=4)
{
  const res = classifyTopicInfo({
    id: '105',
    topicContent: '发展是前进的、上升的运动。',
    type: 4,
    yesAnswer: '正确',
  }, 'Marx');
  assert.strictEqual(res.type, 'rightWrong');
  assert.deepStrictEqual(res.option, ['正确', '错误']);
  assert.strictEqual(res.answer, '正确');
}

// 5. 缺少 id 跳过 & 列表去重汇总
{
  assert.strictEqual(classifyTopicInfo({ topicContent: '无ID', type: 4, yesAnswer: '错误' }, 'Marx'), null);
  const grouped = classifyTopicList([
    { id: '1', topicContent: 's1', type: 1, topicSelect: 'a|b|c|d', yesAnswer: 'A' },
    { id: '1', topicContent: 's1-dup', type: 1, topicSelect: 'a|b|c|d', yesAnswer: 'A' },
    { id: '2', topicContent: 'm1', type: 2, topicSelect: 'a|b|c|d', yesAnswer: 'AB' },
    { id: '3', topicContent: 'f1', type: 3, yesAnswer: '实践|认识' },
    { id: '4', topicContent: 'r1', type: 4, yesAnswer: '错误' },
    { topicContent: 'no-id', type: 4, yesAnswer: '正确' },
  ], 'Marx');
  assert.strictEqual(grouped.subject.length, 4);
  assert.strictEqual(grouped.singleChoice.length, 1);
  assert.strictEqual(grouped.multipleChoice.length, 1);
  assert.strictEqual(grouped.fillingBlank.length, 1);
  assert.strictEqual(grouped.rightWrong.length, 1);
}

console.log('chapterClassify.test.js: all assertions passed');
