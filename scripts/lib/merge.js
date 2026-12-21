/**
 * 新旧题库安全合并（单一来源，pipeline.js / pipeline-incremental.js 共用）
 *
 * 规则（非破坏式，按 id）：
 * - 旧条目全部保留，顺序不变
 * - 新数据中旧库没有的 id 追加到末尾
 * - 缺 id 的异常条目直接丢弃并计数，不进入去重集合
 *
 * 背景：pipeline.js 旧版 merge 用「全对象 JSON 字符串交集」过滤旧数据，
 * 2026-06-08 一次空爬（服务器不可用）把 canonical 数据 45 个文件全部清成 []。
 * id 为源站 snowflake，天然稳定，按 id 合并即可。
 */

/**
 * 按 id 安全合并，可选打标元数据。
 * @param {Array} oldData 旧库条目
 * @param {Array} newData 本次爬取（去重后）条目
 * @param {object} [opts]
 * @param {Map<string,number>} [opts.countMap] 本次运行每个 id 的出现次数（去重前统计，跨题型全局）
 * @param {string} [opts.today] 'YYYY-MM-DD'，新题首收日期
 * @param {string} [opts.source] 本次抓取渠道标识（如 'paper' = 科目模拟卷，'chapter' = 章节练习）
 * 打标语义：
 * - collectedAt = 首次收录日期，一旦写入永不覆盖（旧条目缺字段时补写 today，仅为迁移兜底）
 * - appearCount = 历史累计出现次数；旧条目累加本次次数，新条目取本次次数（至少 1）
 * - source = 首次收录渠道，一旦写入永不覆盖（便于后续按首收渠道拆分）
 * - sources = 命中过的全部渠道去重数组（如 ['paper'] / ['chapter'] / ['paper', 'chapter']），仅在本次抓取实际命中该题时并入
 */
function addSourceTag(item, source, appearedInCurrentRun) {
    if (!source) return;
    if (Array.isArray(item.sources)) {
        item.sources = [...new Set(item.sources.filter(Boolean))];
    } else if (item.source) {
        item.sources = [item.source];
    }
    if (appearedInCurrentRun) {
        if (!item.source) item.source = source;
        if (!Array.isArray(item.sources)) item.sources = [item.source];
        if (!item.sources.includes(source)) item.sources.push(source);
    }
}

function mergeById(oldData, newData, opts = {}) {
    const oldArr = Array.isArray(oldData) ? oldData : [];
    const newArr = Array.isArray(newData) ? newData : [];
    const { countMap, today, source } = opts;
    const runCount = (id) => (countMap ? (countMap.get(String(id)) || 0) : 0);
    const stamp = opts.stamp !== false && Boolean(today || countMap || source); // 未传打标参数则完全不改对象

    const newIdSet = new Set();
    if (stamp && source) {
        for (const item of newArr) {
            if (item && item.id) newIdSet.add(String(item.id));
        }
    }

    const seenIds = new Set();
    const merged = [];
    let droppedNoId = 0;

    // 先放旧数据（保持原顺序，全部保留）
    for (const item of oldArr) {
        if (!item || !item.id) { droppedNoId++; continue; }
        if (seenIds.has(item.id)) continue; // 旧数据内部去重
        seenIds.add(item.id);
        if (stamp) {
            if (!item.collectedAt && today) item.collectedAt = today;
            if (countMap) {
                const add = runCount(item.id);
                // 只在确有增量或已有累计值时写入，避免给从未出现的题造 appearCount:0
                if (add > 0 || item.appearCount !== undefined) {
                    item.appearCount = (Number(item.appearCount) || 0) + add;
                }
            }
            if (source) {
                addSourceTag(item, source, newIdSet.has(String(item.id)));
            }
        }
        merged.push(item);
    }

    // 再追加新数据中旧库没有的
    let added = 0;
    for (const item of newArr) {
        if (!item || !item.id) { droppedNoId++; continue; }
        if (seenIds.has(item.id)) continue;
        seenIds.add(item.id);
        if (stamp) {
            if (today) item.collectedAt = today;            // 首次收录
            if (countMap) item.appearCount = runCount(item.id) || 1;
            if (source) addSourceTag(item, source, true);
        }
        merged.push(item);
        added++;
    }

    return { merged, added, droppedNoId };
}

/**
 * 空爬守卫（2026-10-22 起放宽为全量判定）：
 * 马院服务器对每 IP 设有内容预算（实测约 100 份卷子 / 300 题，用尽后返回空卷），
 * 部分科目 0 题已是常态而非故障；id-safe 合并下「合并 0 新题 = 旧库原样保留」，
 * 无破坏风险。因此仅当本次全部科目都一题未得（疑似服务器整体不可用/登录失效）
 * 才判定为空爬，调用方据此 process.exit(1) 让 CI 跳过 auto-commit 与 R2 上传；
 * 部分科目为 0 时照常合并其余科目（0 题科目由调用方打 ⚠ 日志提醒）。
 */
function isFullEmptyCrawl(subjectTotals) {
    return subjectTotals.length > 0 && subjectTotals.every(t => t.newTotal === 0);
}

module.exports = { mergeById, isFullEmptyCrawl };
