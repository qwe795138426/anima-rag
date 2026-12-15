const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { setTimeout: delay } = require('node:timers/promises');

const apiConfig = { url: 'https://mock.invalid', key: 'synthetic', model: 'test' };
const bm25Config = { enabled: true, dictionary: [] };
const slice = (collectionId, text, index = '1_1') => ({
    collectionId, index, text, apiConfig, bm25Config, tags: [], batch_id: 1,
    timestamp: collectionId === 'B' ? 200 : 100,
});
const query = (ids, searchText = 'lookup', bm25SearchText = 'orchid') => ({
    searchText, bm25SearchText, apiConfig, chatContext: { ids },
    bm25Configs: { chat: ids.map(dbId => ({ dbId, dictionary: [] })), chat_top_k: 10 },
});

// Load only program files in a throwaway ST tree. No live config, vectors or sessions.
async function fixture(t) {
    const root = fs.mkdtempSync(path.join(os.tmpdir(), 'anima-roundtrip-'));
    const dir = path.join(root, 'plugins', 'anima-rag');
    fs.mkdirSync(dir, { recursive: true });
    const source = path.join(__dirname, '..');
    for (const file of fs.readdirSync(source).filter(name => name.endsWith('.js'))) {
        fs.copyFileSync(path.join(source, file), path.join(dir, file));
    }
    fs.symlinkSync(path.join(source, 'node_modules'), path.join(dir, 'node_modules'), 'junction');
    const prior = process.env.ANIMA_BM25_ROOT;
    process.env.ANIMA_BM25_ROOT = path.join(dir, 'data', 'bm25_indexes');
    t.after(() => {
        if (prior === undefined) delete process.env.ANIMA_BM25_ROOT;
        else process.env.ANIMA_BM25_ROOT = prior;
        fs.rmSync(root, { recursive: true, force: true });
    });
    for (const level of ['log', 'warn', 'error']) t.mock.method(console, level, () => {});
    const calls = [];
    const routes = new Map();
    const f = { dir, calls, async reload() {
        for (const file of Object.keys(require.cache)) {
            if (file.startsWith(dir + path.sep)) delete require.cache[file];
        }
        routes.clear();
        await require(path.join(dir, 'index.js')).init({ get() {}, post: (name, fn) => routes.set(name, fn) });
        f.engine = require(path.join(dir, 'bm25_engine.js'));
    }, async request(route, body, status = 200) {
        const res = {
            code: 200, status(code) { this.code = code; return this; },
            send(data) { this.headersSent = true; this.data = data; }, json(data) { this.send(data); },
        };
        await routes.get('/' + route)({ body: structuredClone(body) }, res);
        assert.equal(res.code, status, `${route}: ${JSON.stringify(res.data)}`);
        return res.data;
    } };
    t.mock.method(global, 'fetch', async (url, opts) => {
        assert.equal(url, 'https://mock.invalid/embeddings');
        const { input, model } = JSON.parse(opts.body);
        calls.push([input, model]);
        const override = await f.upstream?.(input, model);
        if (override) return override;
        const embedding = input.startsWith('blue') ? [0.1, 1] : [1, 0.1];
        return Response.json({ data: [{ embedding }] });
    });
    await f.reload();
    return f;
}

test('two chats with equal slice IDs survive hybrid merge, scoped ignore and restart', async t => {
    const f = await fixture(t);
    await Promise.all([f.request('insert', slice('A', 'red orchid')), f.request('insert', slice('B', 'blue orchid'))]);
    for (let i = 0; i < 2; i++) {
        const q = query(['A', 'B']);
        const result = await f.request('query', q);
        assert.deepEqual(result.vector_chat_results.map(m => m.source), ['A', 'B']);
        assert.deepEqual(result.bm25_chat_results.map(m => m.source).sort(), ['A', 'B']);
        assert.equal(result.merged_chat_results.map(m => m.text).join('\n\n'), 'red orchid\n\nblue orchid');
        q.chatContext.strategy = { current_session_id: 'A' };
        q.ignore_ids = ['1_1'];
        assert.deepEqual((await f.request('query', q)).merged_chat_results.map(m => m.source), ['B']);
        await f.reload();
    }
});

test('updates without BM25 and deletes remove old logical slices including independent BM25 IDs', async t => {
    const f = await fixture(t);
    await f.request('insert', slice('A', 'red orchid'));
    await f.request('insert', { ...slice('A', 'new iris'), bm25Config: { enabled: false } });
    assert.deepEqual((await f.request('query', query(['A'], ''))).bm25_chat_results, []);
    await f.request('bm25/rebuild_slice_batch', { collectionId: 'A', slices: [slice('A', 'other orchid')], bm25Config });
    await f.request('delete', { collectionId: 'A', index: '1_1' });
    await f.request('delete', { collectionId: 'A', index: '1_1' });
    await f.reload();
    assert.deepEqual((await f.request('query', query(['A']))).merged_chat_results, []);
});

test('BM25-only batch removal works without creating a vector library', async t => {
    const f = await fixture(t);
    await f.request('bm25/rebuild_slice_batch', { collectionId: 'A', slices: [slice('A', 'red orchid')], bm25Config });
    assert.equal((await f.request('query', query(['A'], ''))).merged_chat_results.length, 1);
    await f.request('delete_batch', { collectionId: 'A', batch_id: 1 });
    await f.reload();
    assert.deepEqual((await f.request('query', query(['A'], ''))).merged_chat_results, []);
    assert.equal(fs.existsSync(path.join(f.dir, 'vectors', 'A')), false);
});

test('BM25 import invalidates hot index and retargets provenance, invalid import keeps data', async t => {
    const f = await fixture(t);
    await f.request('insert', slice('A', 'red orchid'));
    await f.request('insert', slice('B', 'blue orchid'));
    const data = JSON.parse(fs.readFileSync(path.join(f.dir, 'data/bm25_indexes/B.json'), 'utf8'));
    await f.request('bm25/import_single', { libName: 'A', data });
    const lookup = async () => (await f.request('query', query(['A'], ''))).merged_chat_results.map(m => [m.source, m.text]);
    assert.deepEqual(await lookup(), [['A', 'blue orchid']]);
    await f.request('bm25/import_single', { libName: 'A', data: {} }, 400);
    await f.reload();
    assert.deepEqual(await lookup(), [['A', 'blue orchid']]);
});

test('same-session requests commit echo in submission order, other sessions progress independently', async t => {
    const f = await fixture(t);
    for (const id of ['A', 'B']) {
        await f.request('insert', slice(id, 'red orchid'));
        await f.request('insert', slice(id, 'blue orchid', '1_2'));
    }
    const echo = (id, text) => f.request('query', { sessionId: id, searchText: text, apiConfig,
        chatContext: { ids: [id], strategy: { enabled: true, steps: [{ type: 'base', count: 1 }] } } });
    let release;
    const gate = new Promise(resolve => { release = resolve; });
    f.upstream = input => input === 'red slow' ? gate : null;
    const first = echo('A', 'red slow');
    const second = echo('A', 'blue next');
    const other = await echo('B', 'blue other');
    assert.deepEqual(other.merged_chat_results.map(m => m.source), ['B']);
    await delay(15);
    release();
    await first;
    const result = await second;
    assert.deepEqual(result.merged_chat_results.map(m => [m.text, m.is_echo]), [['red orchid', true], ['blue orchid', false]]);
    await f.reload();
    const resumed = await echo('A', 'red after');
    assert.ok(resumed.merged_chat_results.some(m => m.is_echo && m.text === 'blue orchid'));
});

test('collection removal waits for queued writes and invalidates normalized cache', async t => {
    const f = await fixture(t);
    const name = 'A name';
    await f.request('insert', slice(name, 'old orchid'));
    f.upstream = async () => { await delay(15); };
    const pending = f.request('insert', slice(name, 'new orchid'));
    await Promise.all([pending, f.request('delete_collection', { collectionId: name })]);
    const result = await f.request('query', query([name]));
    assert.equal(result.vector_chat_results.length, 0);
    assert.equal(result.bm25_chat_results.length, 1, 'explicit vector library removal keeps the independent BM25 library');
    assert.equal(fs.existsSync(path.join(f.dir, 'vectors', 'A_name')), false);
});

test('failed BM25 persistence rolls back replacement and permits retry after reload', async t => {
    const f = await fixture(t);
    await f.request('insert', slice('A', 'old orchid'));
    const fail = t.mock.method(f.engine, 'upsertDocument', async () => { throw Error('synthetic disk error'); });
    await f.request('insert', slice('A', 'new orchid'), 500);
    fail.mock.restore();
    await f.reload();
    const old = await f.request('query', query(['A']));
    assert.deepEqual([old.vector_chat_results[0].text, old.bm25_chat_results[0].text], ['old orchid', 'old orchid']);
    await f.request('insert', slice('A', 'new orchid'));
    await f.reload();
    assert.deepEqual((await f.request('query', query(['A']))).merged_chat_results.map(m => m.text), ['new orchid']);
});

test('repeated queries share only successful embeddings and preserve model and credential boundaries', async t => {
    const f = await fixture(t);
    await f.request('insert', slice('A', 'red orchid'));
    f.calls.length = 0;
    f.upstream = async () => { await delay(5); };
    const q = query(['A']);
    await Promise.all(Array.from({ length: 12 }, () => f.request('query', q)));
    const cold = f.calls.length;
    await f.request('query', q);
    const hot = f.calls.length - cold;
    for (const change of [{ model: 'alternate' }, { key: 'another' }]) {
        await f.request('query', { ...q, apiConfig: { ...apiConfig, ...change } });
    }
    t.diagnostic(`embedding calls cold/hot/changed: ${cold}/${hot}/${f.calls.length - cold - hot}`);
    assert.deepEqual([cold, hot, f.calls.length], [1, 0, 3]);
    await f.request('delete_batch', { collectionId: 'A', batch_id: 1 });
    assert.deepEqual((await f.request('query', q)).merged_chat_results, []);
    f.upstream = () => Response.json({ error: 'busy' }, { status: 503 });
    await f.request('query', query(['A'], 'retry'), 500);
    f.upstream = null;
    await f.request('query', query(['A'], 'retry'));
    assert.equal(f.calls.filter(([text]) => text === 'retry').length, 2);
});

test('actual BM25 rename failure evicts dirty memory and rolls back vector deletion', async t => {
    const f = await fixture(t);
    await f.request('insert', slice('A', 'red orchid'));
    const rename = fs.renameSync;
    const failure = t.mock.method(fs, 'renameSync', (from, to) => {
        if (to === path.join(f.dir, 'data/bm25_indexes/A.json')) throw Error('synthetic ENOSPC');
        return rename(from, to);
    });
    await f.request('delete_batch', { collectionId: 'A', batch_id: 1 }, 500);
    failure.mock.restore();
    const q = query(['A']);
    for (let i = 0; i < 2; i++) {
        const found = await f.request('query', q);
        assert.equal(found.vector_chat_results.length, 1);
        assert.equal(found.bm25_chat_results.length, 1);
        await f.reload();
    }
    await f.request('delete_batch', { collectionId: 'A', batch_id: 1 });
    assert.deepEqual(fs.readdirSync(path.join(f.dir, 'vectors/A')), ['index.json']);
});

test('rebuild batch replaces the existing UUID and keeps only the latest text per logical index', async t => {
    const f = await fixture(t);
    await f.request('insert', slice('A', 'old orchid'));
    await f.request('bm25/rebuild_slice_batch', { collectionId: 'A', slices: [slice('A', 'new iris')], bm25Config });
    await f.reload();
    assert.deepEqual((await f.request('query', query(['A'], ''))).bm25_chat_results, []);
    assert.equal((await f.request('query', query(['A'], '', 'iris'))).bm25_chat_results[0].text, 'new iris');
});

test('KB reimport with a failed chunk keeps previously published prompt text', async t => {
    const f = await fixture(t);
    const body = { fileName: 'guide.txt', fileContent: 'orchid first|orchid last', settings: { delimiter: '|' }, apiConfig, bm25Config };
    await f.request('import_knowledge', body);
    const q = { searchText: 'red', bm25SearchText: 'orchid', apiConfig, kbContext: { ids: ['kb_guide'] }, bm25Configs: { kb: [{ dbId: 'kb_guide', dictionary: [] }] } };
    const lookup = async () => (await f.request('query', q)).merged_kb_results.map(m => [m.doc_name, m.chunk_index, m.text]);
    const expected = [['guide.txt', 0, 'orchid first'], ['guide.txt', 1, 'orchid last']];
    assert.deepEqual(await lookup(), expected);
    f.upstream = text => text === 'fail' ? Response.json({}, { status: 503 }) : null;
    await f.request('import_knowledge', { ...body, fileContent: 'replacement|fail' }, 500);
    await f.reload();
    assert.deepEqual(await lookup(), expected);
    assert.equal((await f.request('import_knowledge', body)).count, 2);
});

test('partial re-embedding cannot publish a mixed index or drop existing records', async t => {
    const f = await fixture(t);
    const original = await f.request('insert', slice('A', 'red orchid'));
    await f.request('insert', slice('A', 'blue orchid', '1_2'));
    const lookup = async () => (await f.request('query', query(['A']))).vector_chat_results.map(m => m.id);
    const ids = await lookup();
    assert.ok(ids.includes(original.vectorId));
    f.upstream = text => text === 'blue orchid' ? Response.json({}, { status: 503 }) : null;
    for (const route of ['rebuild_collection', 'rebuild_vector_from_bm25']) {
        await f.request(route, { collectionId: 'A', apiConfig }, 500);
        await f.reload();
        assert.deepEqual(await lookup(), ids);
    }
    f.upstream = null;
    for (const route of ['rebuild_collection', 'rebuild_vector_from_bm25']) {
        await f.request(route, { collectionId: 'A', apiConfig });
        await f.reload();
        assert.deepEqual(await lookup(), ids);
    }
});

test('session echo does not reuse another collection with copied IDs', async t => {
    const f = await fixture(t);
    await f.request('insert', slice('A', 'red orchid'));
    await f.request('insert', slice('A', 'blue orchid', '1_2'));
    fs.cpSync(path.join(f.dir, 'vectors/A'), path.join(f.dir, 'vectors/B'), { recursive: true });
    const echo = (id, text) => f.request('query', { sessionId: 'test', searchText: text, apiConfig,
        chatContext: { ids: [id], strategy: { enabled: true, steps: [{ type: 'base', count: 1 }] } } });
    await echo('A', 'red');
    assert.deepEqual((await echo('B', 'blue')).merged_chat_results.map(m => m.source), ['B']);
});

test('empty and numeric slice IDs preserve the query response contract', async t => {
    const f = await fixture(t);
    const empty = await f.request('query', {});
    for (const key of ['merged_chat_results', 'merged_kb_results', 'vector_chat_results', 'bm25_chat_results']) assert.deepEqual(empty[key], []);
    await f.request('insert', slice('A', 'red orchid', 0));
    await f.request('insert', slice('A', 'red second', 1));
    assert.equal((await f.request('query', query(['A']))).merged_chat_results.length, 2);
    await f.request('delete', { collectionId: 'A', index: 0 });
    assert.deepEqual((await f.request('query', query(['A']))).merged_chat_results.map(m => m.index), [1]);
});

const interceptorPath = path.resolve(__dirname, '../../../public/scripts/extensions/third-party/Anima-Memory-System/scripts/interceptor.js');

test('caller integration: Anima-Memory-System formatters consume both merged arrays', { skip: !fs.existsSync(interceptorPath) }, async t => {
    const f = await fixture(t);
    await f.request('insert', slice('A', 'red orchid'));
    await f.request('insert', slice('B', 'blue orchid'));
    await f.request('import_knowledge', { fileName: 'guide.txt', fileContent: 'orchid one|orchid two', settings: { delimiter: '|' }, apiConfig, bm25Config });
    const q = query(['A', 'B']);
    q.kbContext = { ids: ['kb_guide'] };
    q.bm25Configs.kb = [{ dbId: 'kb_guide', dictionary: [] }];
    const response = await f.request('query', q);
    const source = fs.readFileSync(interceptorPath, 'utf8');
    const functions = source.match(/^function formatMerged(?:Chat|Kb)\([^)]*\)\s*\{[\s\S]*?^\}/gm);
    assert.equal(functions?.length, 2);
    const prompt = require('node:vm').runInNewContext(`${functions.join('\n')}\nformatMergedChat(payload.merged_chat_results) + '\\n' + formatMergedKb(payload.merged_kb_results)`, { payload: response }, { timeout: 1000 });
    assert.equal(prompt, 'red orchid\n\nblue orchid\n[Source: guide.txt]\norchid one\n...\norchid two');
});

test('missing vector manifest stays absent on read', async t => {
    const f = await fixture(t);
    const folder = path.join(f.dir, 'vectors/A');
    fs.mkdirSync(folder);
    await f.request('query', query(['A']));
    assert.deepEqual(fs.readdirSync(folder), []);
});

test('single BM25 rebuild follows pending insert', async t => {
    const f = await fixture(t);
    f.upstream = async () => { await delay(10); };
    await Promise.all([
        f.request('insert', slice('A', 'old orchid')),
        f.request('bm25/rebuild_slice', slice('A', 'new iris')),
    ]);
    await f.reload();
    assert.equal((await f.request('query', query(['A'], '', 'iris'))).bm25_chat_results[0]?.text, 'new iris');
});

test('invalid zip replacement leaves existing collection readable after reload', async t => {
    const f = await fixture(t);
    await f.request('insert', slice('A', 'red orchid'));
    await f.request('import_collection', { collectionId: 'A', force: true, zipData: Buffer.from('broken').toString('base64') }, 500);
    await f.reload();
    assert.equal((await f.request('query', query(['A']))).vector_chat_results[0]?.text, 'red orchid');
    await f.request('insert', slice('B', 'blue orchid'));
    const zip = new (require('adm-zip'))();
    zip.addLocalFolder(path.join(f.dir, 'vectors/B'));
    const zipData = zip.toBuffer().toString('base64');
    await f.request('import_collection', { collectionId: 'A', force: true, zipData });
    assert.equal((await f.request('query', query(['A']))).vector_chat_results[0]?.text, 'blue orchid');
    await f.reload();
    assert.equal((await f.request('query', query(['A']))).vector_chat_results[0]?.text, 'blue orchid');
});

test('incompatible embedding dimensions cannot replace previous state', async t => {
    const f = await fixture(t);
    await f.request('insert', slice('A', 'red orchid'));
    await f.request('insert', slice('A', 'blue orchid', '1_2'));
    f.upstream = () => Response.json({ data: [{ embedding: [1, 0, 0] }] });
    await f.request('insert', slice('A', 'changed orchid'), 500);
    f.upstream = null;
    assert.deepEqual((await f.request('query', query(['A']))).merged_chat_results.map(m => m.text), ['red orchid', 'blue orchid']);
});

test('corrupt session remains available for recovery while normal retrieval continues', async t => {
    const f = await fixture(t);
    await f.request('insert', slice('A', 'red orchid'));
    await f.request('insert', slice('A', 'blue orchid', '1_2'));
    const session = path.join(f.dir, 'data/sessions/A.json');
    fs.mkdirSync(path.dirname(session), { recursive: true });
    fs.writeFileSync(session, 'damaged');
    const result = await f.request('query', { ...query(['A']), sessionId: 'A' });
    assert.deepEqual(result.merged_chat_results.map(m => m.text), ['red orchid', 'blue orchid']);
    assert.equal(fs.readFileSync(session, 'utf8'), 'damaged');
});

test('invalid upstream embedding never replaces valid memory', async t => {
    const f = await fixture(t);
    await f.request('insert', slice('A', 'old orchid'));
    f.upstream = () => Response.json({ data: [{ embedding: [] }] });
    await f.request('insert', slice('A', 'new orchid'), 500);
    f.upstream = null;
    await f.reload();
    assert.equal((await f.request('query', query(['A']))).merged_chat_results[0].text, 'old orchid');
});
