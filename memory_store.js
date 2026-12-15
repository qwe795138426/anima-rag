const fs = require('node:fs');
const path = require('node:path');
const { randomUUID, createHash } = require('node:crypto');
const { getLocalIndex } = require('./lazy_vectra');
const { normalizeCollectionId } = require('./ignore_filter');

function atomicWrite(file, text) {
    const temp = `${file}.${randomUUID()}.tmp`;
    try {
        fs.writeFileSync(temp, text, { flag: 'wx' });
        fs.renameSync(temp, file);
    } finally {
        fs.rmSync(temp, { force: true });
    }
}

function createQueue() {
    const tails = new Map();
    return async (id, task) => {
        const key = normalizeCollectionId(id);
        if (!key || key === '.' || key === '..') throw Error('Invalid storage ID');
        const previous = tails.get(key) || Promise.resolve();
        const next = previous.then(() => task(), () => task());
        tails.set(key, next);
        try {
            return await next;
        } finally {
            if (tails.get(key) === next) tails.delete(key);
        }
    };
}

// Cache only the query vector. Every request still applies current indexes, filters and echo state.
function cacheEmbeddings(fetchEmbedding) {
    const pending = new Map();
    const vectors = new Map();
    return async (text, config) => {
        if (!config?.key) throw Error('API Key missing');
        const key = createHash('sha256').update(JSON.stringify([
            config.url, config.model, config.key, text,
        ])).digest('hex');
        const cached = vectors.get(key);
        if (cached?.expires > Date.now()) return cached.vector;
        if (pending.has(key)) return pending.get(key);
        const request = fetchEmbedding(text, config);
        pending.set(key, request);
        try {
            const vector = await request;
            if (vector.length <= 16384) {
                vectors.delete(key);
                if (vectors.size >= 128) vectors.delete(vectors.keys().next().value);
                vectors.set(key, { vector, expires: Date.now() + 60000 });
            }
            return vector;
        } finally {
            pending.delete(key);
        }
    };
}

function removeMetadata(folder, items) {
    let count = 0;
    for (const { metadataFile } of items) {
        if (!metadataFile || path.basename(metadataFile) !== metadataFile || metadataFile === 'index.json') continue;
        try {
            fs.unlinkSync(path.join(folder, metadataFile));
            count++;
        } catch (error) {
            if (error.code !== 'ENOENT') console.warn('[Anima] Metadata cleanup failed', error.message);
        }
    }
    return count;
}

// Use Vectra's public alternate index name and batch API. Metadata has unique file
// names, so old files can stay live until both index updates have succeeded.
async function stageVectors(index, removed, additions, syncBM25 = async () => {}) {
    const added = [];
    if (!index || (!removed.length && !additions.length)) {
        await syncBM25(added);
        return { added, physicalCount: 0 };
    }
    if (additions.length) {
        const removedIds = new Set(removed.map(item => item.id));
        const retained = (await index.listItems()).find(item => !removedIds.has(item.id));
        const dimensions = retained?.vector.length ?? additions[0].vector.length;
        if (additions.some(item => item.vector.length !== dimensions)) {
            throw Error('Inconsistent embedding dimensions. Rebuild the whole collection when changing models.');
        }
    }
    const folder = index.folderPath;
    const live = path.join(folder, index.indexName);
    const name = `${randomUUID()}.pending`;
    const pending = path.join(folder, name);
    const backup = pending + '.old';
    const staged = new (getLocalIndex())(folder, name);
    let committed = false;
    let published = false;
    try {
        await fs.promises.copyFile(live, pending, fs.constants.COPYFILE_FICLONE);
        await staged.beginUpdate();
        for (const item of removed) await staged.deleteItem(item.id);
        for (const item of additions) added.push(await staged.insertItem(item));
        await staged.endUpdate();
        // Retain the previous manifest for rollback if BM25 persistence fails.
        try {
            fs.linkSync(live, backup);
        } catch {
            fs.copyFileSync(live, backup);
        }
        fs.renameSync(pending, live);
        published = true;
        try {
            await syncBM25(added);
        } catch (error) {
            fs.renameSync(backup, live);
            published = false;
            throw error;
        }
        committed = true;
        return { added, physicalCount: removeMetadata(folder, removed) };
    } finally {
        staged.cancelUpdate();
        if (!published) removeMetadata(folder, added);
        fs.rmSync(pending, { force: true });
        // Preserve both generations if the filesystem rejected rollback itself.
        if (committed || !published) fs.rmSync(backup, { force: true });
    }
}

module.exports = { atomicWrite, createQueue, cacheEmbeddings, stageVectors };
