// merge.js 回归测试——本模块是 2026-06-08 空爬清库事故的修复，
// 「旧库非空 + 新数据空 → 绝不返回 []」是最高优先级不变量。
// 纯 node 运行：node scripts/test/merge.test.js
const { mergeById, isFullEmptyCrawl } = require('../lib/merge.js');

let failures = 0;
function check(name, cond, detail) {
    if (cond) { console.log(`  ✓ ${name}`); }
    else { failures++; console.error(`  ✗ ${name} ${detail || ''}`); }
}
const q = (id, extra = {}) => ({ id, questionStem: `题${id}`, ...extra });

// ---- 1. 事故回归：空爬不毁数据 ----
console.log('[1] 空爬守卫（事故回归）');
{
    const oldData = [q('a'), q('b'), q('c')];
    const { merged, added } = mergeById(oldData, []);
    check('旧库非空 + 新数据空 → 原样返回，绝不 []', merged.length === 3 && merged.map(x => x.id).join(',') === 'a,b,c', `实际 ${JSON.stringify(merged.map(x => x.id))}`);
    check('added = 0', added === 0);

    const violations = isFullEmptyCrawl([
        { subject: 'Marx', oldTotal: 100, newTotal: 0 },
        { subject: 'CMH', oldTotal: 80, newTotal: 12 },
        { subject: 'New', oldTotal: 0, newTotal: 0 },
    ]);
    check('部分科目 0 题 → 不判定空爬（2026-10-22 起照常合并其余科目）', violations === false, JSON.stringify(violations));
    check('全部科目 0 题 → 判定空爬（中止，CI 跳过提交/上传）', isFullEmptyCrawl([
        { subject: 'Marx', oldTotal: 100, newTotal: 0 },
        { subject: 'CMH', oldTotal: 80, newTotal: 0 },
    ]) === true);
    check('空列表 → 不判定空爬', isFullEmptyCrawl([]) === false);
    check('仅一科有题的生产指纹（10-22 两次）→ 不判定空爬', isFullEmptyCrawl([
        { subject: 'XiIntro', oldTotal: 465, newTotal: 300 },
        { subject: 'Marx', oldTotal: 1114, newTotal: 0 },
        { subject: 'CCPH', oldTotal: 1068, newTotal: 0 },
    ]) === false);
}

// ---- 2. 增量合并语义 ----
console.log('[2] 按 id 增量合并');
{
    const oldData = [q('a'), q('b')];
    const newData = [q('b'), q('c'), q('d')];
    const { merged, added, droppedNoId } = mergeById(oldData, newData);
    check('旧条目保序在前，新 id 追加在后', merged.map(x => x.id).join(',') === 'a,b,c,d');
    check('added = 2（c、d）', added === 2);
    check('无丢弃', droppedNoId === 0);
    check('旧对象引用不换（元数据原地保留）', merged[0] === oldData[0]);
}

// ---- 3. 元数据打标语义 ----
console.log('[3] collectedAt / appearCount 打标');
{
    const today = '2026-10-19';
    const oldData = [
        q('a', { collectedAt: '2026-06-01', appearCount: 5 }),   // 完整旧条目
        q('b', { collectedAt: '2026-06-01' }),                    // 旧条目无累计
        q('c'),                                                   // 迁移兜底：缺 collectedAt
    ];
    const newData = [q('d')];
    const countMap = new Map([['a', 3], ['d', 2]]); // 本次 a 出现 3 次，d 出现 2 次
    const { merged } = mergeById(oldData, newData, { countMap, today });

    check('旧条目 collectedAt 永不覆盖', merged[0].collectedAt === '2026-06-01' && merged[1].collectedAt === '2026-06-01');
    check('旧条目缺 collectedAt 时补 today', merged[2].collectedAt === today);
    check('旧条目 appearCount 累加本次出现数', merged[0].appearCount === 8, `实际 ${merged[0].appearCount}`);
    check('旧条目无累计且本次未出现 → 不造 appearCount', merged[1].appearCount === undefined && merged[2].appearCount === undefined);
    check('新条目 collectedAt = today', merged[3].collectedAt === today);
    check('新条目 appearCount = 本次出现数', merged[3].appearCount === 2, `实际 ${merged[3].appearCount}`);
}
{
    // countMap 缺席时不虚构出现次数（与存量回填「不造 appearCount」一致），|| 1 仅兜 countMap 缺 id
    const { merged } = mergeById([], [q('x')], { today: '2026-10-19' });
    check('无 countMap 时不虚构 appearCount（collectedAt 仍打标）', merged[0].appearCount === undefined && merged[0].collectedAt === '2026-10-19');
    const { merged: m1 } = mergeById([], [q('y')], { countMap: new Map(), today: '2026-10-19' });
    check('countMap 缺 id 时新条目 appearCount 兜底为 1', m1[0].appearCount === 1);
}
{
    // 不传打标参数 → 对象完全不改（纯净合并）
    const oldData = [q('a')];
    mergeById(oldData, [q('b')]);
    check('未传打标参数时旧对象零改动', Object.keys(oldData[0]).join(',') === 'id,questionStem');
}

// ---- 4. 异常输入防御 ----
console.log('[4] 异常输入');
{
    const { merged, droppedNoId } = mergeById([q('a'), null, { questionStem: '无id' }], [q('b'), undefined, {}]);
    check('缺 id / null 条目丢弃并计数', droppedNoId === 4 && merged.map(x => x.id).join(',') === 'a,b', `dropped=${droppedNoId}`);
    const { merged: m2 } = mergeById(null, undefined);
    check('非数组输入安全（视作空）', Array.isArray(m2) && m2.length === 0);
    const dup = mergeById([q('a'), q('a', { collectedAt: '2026-06-01' })], [q('a')]);
    check('旧数据内部重复 id 去重', dup.merged.length === 1);
}

// ---- 5. 抓取渠道打标（paper / chapter） ----
console.log('[5] 抓取渠道打标（paper / chapter）');
{
    const oldData = [
        q('a', { collectedAt: '2026-06-01', appearCount: 10, source: 'paper', sources: ['paper'] }),
        q('b', { collectedAt: '2026-06-01', appearCount: 5, source: 'paper', sources: ['paper'] }),
        q('c', { collectedAt: '2026-12-21', source: 'chapter', sources: ['chapter'] }),
    ];
    // 章节练习命中了 a（跨渠道重合）与 d（章节独有新题），未命中 b
    const { merged, added } = mergeById(oldData, [q('a'), q('d')], { today: '2026-12-21', source: 'chapter' });
    check('新题写入 source=chapter 且 sources=[chapter]', added === 1 && merged[3].source === 'chapter' && JSON.stringify(merged[3].sources) === '["chapter"]');
    check('旧题跨渠道命中：保留原 source=paper，sources 追加 chapter', merged[0].source === 'paper' && JSON.stringify(merged[0].sources) === '["paper","chapter"]');
    check('旧题本次未命中：不误加 chapter 渠道', merged[1].source === 'paper' && JSON.stringify(merged[1].sources) === '["paper"]');
    check('章节旧题未命中保持不变', merged[2].source === 'chapter' && JSON.stringify(merged[2].sources) === '["chapter"]');

    // 反向：模拟卷命中了章节旧题 c，保留原 source=chapter，sources 追加 paper，且重复命中 a 不重复写入 paper
    const { merged: m2 } = mergeById(merged, [q('a'), q('c')], { today: '2026-12-22', source: 'paper' });
    check('模拟卷命中章节题：保留原 source=chapter，sources 追加 paper', m2[2].source === 'chapter' && JSON.stringify(m2[2].sources) === '["chapter","paper"]');
    check('同渠道重复命中不重复写入 sources', JSON.stringify(m2[0].sources) === '["paper","chapter"]');
}

console.log(failures === 0 ? '\n全部通过' : `\n${failures} 项失败`);
process.exit(failures === 0 ? 0 : 1);
