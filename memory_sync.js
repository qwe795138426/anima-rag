const fs = require('node:fs');
const path = require('node:path');
const { createHash } = require('node:crypto');
const { atomicWrite, stageVectors } = require('./memory_store');
const { normalizeCollectionId } = require('./ignore_filter');

const digest = value => createHash('sha256').update(JSON.stringify(value)).digest('hex');
const conflict = (retryable = false) => Object.assign(Error('Worldbook changed or has not finished saving'), { status: 409, retryable });

// Read only the bound book in the authenticated user's world directory. Ignore
// the two UI sync flags: changing them must not change a slice's identity.
function source(user, book, retryable = false) {
    if (!book || typeof book !== 'string' || /[/\\\0]/.test(book)) throw Error('Invalid worldbook name');
    const file = path.join(user.directories.worlds, book + '.json');
    if (!fs.existsSync(file)) throw conflict(retryable);
    const { entries } = JSON.parse(fs.readFileSync(file, 'utf8'));
    if (!entries || typeof entries !== 'object') throw Error('Invalid worldbook');
    const docs = new Map();
    for (const entry of Object.values(entries)) {
        if (entry?.extra?.createdBy !== 'anima_summary') continue;
        for (const item of entry.extra.history || []) {
            const index = String(item.unique_id ?? item.index);
            if (docs.has(index) || !/^[\w.-]+$/.test(index)) throw Error('Invalid or duplicate slice');
            const tag = `<${index}>`;
            const start = entry.content.indexOf(tag);
            const end = entry.content.indexOf(`</${index}>`, start + tag.length);
            if (start < 0 || end < 0) continue;
            const text = entry.content.slice(start + tag.length, end);
            if (!text.trim()) continue;
            const doc = { index, text, tags: item.tags || [], modified: item.last_modified,
                timestamp: Number(item.narrative_time) || Date.parse(item.narrative_time) || 0, batch_id: item.batch_id ?? -1 };
            doc.id = 'ams-' + digest([book, doc]);
            docs.set(index, doc);
        }
    }
    return docs;
}

function createMemorySync({ root, bm25Engine, runInQueue, getIndex, getEmbedding, activeIndexes }) {
    const dir = path.join(root, 'data', 'memory_sources');
    const binding = id => path.join(dir, digest(id) + '.json');
    function filter(user) {
        const loaded = new Map();
        return item => {
            const id = normalizeCollectionId(item.source);
            if (!loaded.has(id)) {
                let docs;
                try {
                    if (fs.existsSync(binding(id))) {
                        const { book } = JSON.parse(fs.readFileSync(binding(id), 'utf8'));
                        docs = source(user, book);
                    }
                } catch { docs = new Map(); } // Missing/corrupt source: fail closed, including echo hits.
                loaded.set(id, docs);
            }
            const docs = loaded.get(id);
            if (!docs) return !String(item.id).startsWith('ams-');
            const doc = docs.get(String(item.index));
            if (!doc || item.text !== doc.text) return false;
            if (String(item.id).startsWith('ams-') && item.id !== doc.id) return false;
            item.version = doc.id;
            return true;
        };
    }

    async function apply(user, id, body) {
        const { book, expected, vector, bm25Config, apiConfig, repair } = body;
        const docs = source(user, book, true);
        const selected = new Set();
        for (const { index, text, modified } of expected) {
            const doc = docs.get(String(index));
            if ((doc?.text ?? null) !== text || (doc && doc.modified !== modified)) throw conflict(true);
            selected.add(String(index));
        }
        if (repair && [...docs.keys()].some(key => !selected.has(key))) throw conflict();
        const check = () => {
            const latest = source(user, book);
            if (docs.size !== latest.size || [...docs].some(([key, doc]) => latest.get(key)?.id !== doc.id)) throw conflict();
        };
        fs.mkdirSync(dir, { recursive: true, mode: 0o700 });
        if (fs.existsSync(binding(id))) {
            if (JSON.parse(fs.readFileSync(binding(id), 'utf8')).book !== book) throw conflict();
        } else {
            atomicWrite(binding(id), JSON.stringify({ book }));
        }
        const wanted = [...docs.values()].filter(d => selected.has(d.index));
        const result = { success: true, versions: Object.fromEntries(wanted.map(d => [d.index, d.id])), vector: false, bm25: false, failed: [] };
        // Independent writes. A failed half remains dirty. Versioned document
        // IDs let a repair reuse successful embeddings even after a restart.
        try {
            activeIndexes.delete(id);
            const target = await getIndex(id, !!vector && !!wanted.length);
            const items = target ? await target.listItems() : [];
            const keep = new Set();
            const removed = items.filter(item => {
                const key = String(item.metadata.index);
                const doc = docs.get(key);
                // A legacy mixed collection can contain unrelated imported
                // rows. Prune only managed or explicitly selected records.
                if (!doc) return selected.has(key) || String(item.id).startsWith('ams-');
                if (!selected.has(key)) return false;
                if (item.id !== doc.id || keep.has(key)) return true;
                if (item.metadataFile) {
                    try {
                        const data = JSON.parse(fs.readFileSync(path.join(target.folderPath, item.metadataFile), 'utf8'));
                        if (data.text !== doc.text) return true;
                    } catch { return true; }
                }
                keep.add(key);
                return false;
            });
            const additions = [];
            if (vector) for (const doc of wanted) {
                if (keep.has(doc.index)) continue;
                check();
                const embedding = await getEmbedding(doc.text, apiConfig);
                additions.push({ id: doc.id, vector: embedding, metadata: doc });
            }
            check();
            await stageVectors(target, removed, additions, check);
            result.vector = !!vector;
        } catch (error) {
            if (error.status === 409) throw error;
            result.failed.push('vector');
        } finally { activeIndexes.delete(id); }
        check();
        try {
            const file = path.join(bm25Engine.root, `${id}.json`);
            bm25Engine.activeIndexes.delete(id);
            if (repair && bm25Config?.enabled) {
                await bm25Engine.buildIndex(id, wanted, bm25Config.dictionary || [], 'chat');
            } else {
                if (fs.existsSync(file)) {
                    const old = Object.values(JSON.parse(fs.readFileSync(file, 'utf8')).storedFields);
                    const obsolete = old.filter(item => (!docs.has(String(item.index)) && String(item.id).startsWith('ams-')) ||
                        (selected.has(String(item.index)) && item.id !== docs.get(String(item.index))?.id));
                    if (obsolete.length) await bm25Engine.deleteDocuments(id, obsolete.map(d => d.id));
                }
                if (bm25Config?.enabled && wanted.length) await bm25Engine.buildIndexBatch(id, wanted, bm25Config);
            }
            result.bm25 = !!bm25Config?.enabled;
        } catch {
            bm25Engine.activeIndexes.delete(id);
            result.failed.push('bm25');
        }
        check();
        result.success = !result.failed.length;
        return result;
    }

    async function sync(req, res) {
        const id = normalizeCollectionId(req.body.collectionId);
        if (!req.user?.directories?.worlds || !id || !Array.isArray(req.body.expected)) return res.status(400).json({ success: false });
        try {
            res.json(await runInQueue(id, () => apply(req.user, id, req.body)));
        } catch (error) {
            res.status(error.status || 500).json({ success: false, retryable: error.retryable === true, message: 'Memory source unavailable or changed' });
        }
    }
    return { sync, filter };
}

module.exports = { createMemorySync };
