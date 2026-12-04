import { createHash, randomBytes } from 'node:crypto';
import { execFile, execFileSync, spawn } from 'node:child_process';
import { once } from 'node:events';
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, realpathSync, rmSync, statSync, symlinkSync, writeFileSync } from 'node:fs';
import { createServer } from 'node:net';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createInterface } from 'node:readline';
import { setTimeout as delay } from 'node:timers/promises';
import { promisify } from 'node:util';

const command = promisify(execFile);
const [manifestFile, outDir, browser, warmCount, ...buildArguments] = process.argv.slice(2);
const report = { repetitions: Number(warmCount), results: [], failures: [] };
const referenceDigests = new Map();
const elapsed = start => performance.now() - start;
const digest = value => createHash('sha256').update(JSON.stringify(value)).digest('hex');
const normalized = value => value.normalize('NFC').replace(/\s+/gu, ' ').trim();

function canonical(value) {
    if (Array.isArray(value)) return value.map(canonical);
    if (value && typeof value === 'object') {
        const ready = typeof value.operation === 'string' && value.arguments && typeof value.arguments === 'object';
        const keys = Object.keys(value).sort()
            .filter(key => !(ready && (key === 'request_id' || key === 'format')));
        return Object.fromEntries(keys.map(key => [key, canonical(value[key])]));
    }
    return value;
}

function privateEnvironment(home) {
    return {
        PATH: process.env.PATH, LANG: 'C.UTF-8', HOME: home, XDG_CONFIG_HOME: home,
        XDG_STATE_HOME: home, XDG_DATA_HOME: home, XDG_CACHE_HOME: home,
    };
}

function scratchParent(archive) {
    // Btrfs subvolumes on the same filesystem may have different device numbers.
    const device = path => {
        const mounted = realpathSync(path);
        const field = name => execFileSync('findmnt', ['-n', '-o', name, '-T', mounted],
            { encoding: 'utf8', timeout: 5000 }).trim().split('\n').at(-1);
        return field('UUID') || field('MAJ:MIN');
    };
    const source = device(archive);
    const parent = [tmpdir(), outDir].find(path => device(path) === source);
    if (!parent) throw Error('choose managed scratch or a bench root on the archive filesystem');
    return parent;
}

async function waitUntil(check, failure, timeoutMs = 15000) {
    const until = performance.now() + timeoutMs;
    do {
        const value = await check();
        if (value) return value;
        await delay(20);
    } while (performance.now() < until);
    throw Error(failure);
}

async function stop(child) {
    if (!child || child.exitCode !== null || child.signalCode) return;
    const exited = once(child, 'exit');
    child.kill('SIGTERM');
    await Promise.race([exited, delay(5000, undefined, { ref: false })]);
    if (child.exitCode === null && !child.signalCode) {
        child.kill('SIGKILL');
        await exited;
    }
}

async function port() {
    const server = createServer();
    server.listen(0, '127.0.0.1');
    await once(server, 'listening');
    const assigned = server.address().port;
    await new Promise(resolve => server.close(resolve));
    return assigned;
}

function calls(send) {
    let next = 0;
    const pending = new Map();
    return {
        receive(response) {
            const resolve = pending.get(response.id);
            if (!resolve) return;
            pending.delete(response.id);
            resolve(response);
        },
        async request(method, params) {
            const id = ++next;
            let timeout;
            try {
                const answer = await new Promise((resolve, reject) => {
                    pending.set(id, resolve);
                    timeout = setTimeout(() => reject(Error(method + ' timed out')), 15000);
                    send({ jsonrpc: '2.0', id, method, params });
                });
                if (answer.error) throw Error(method + ' returned a protocol error');
                return answer.result;
            } finally {
                clearTimeout(timeout);
                pending.delete(id);
            }
        },
    };
}

async function mcpClient(child) {
    child.stdin.on('error', () => {});
    const send = message => child.stdin.write(JSON.stringify(message) + '\n');
    const connection = calls(send);
    createInterface({ input: child.stdout }).on('line', line => connection.receive(JSON.parse(line)));
    await connection.request('initialize', {
        protocolVersion: '2025-11-25', capabilities: {}, clientInfo: { name: 'polylogue-bench', version: '1' },
    });
    send({ jsonrpc: '2.0', method: 'notifications/initialized' });
    return async args => {
        const response = await connection.request('tools/call', {
            name: 'polylogue_read', arguments: { operation: 'rows', arguments: args },
        });
        return response.structuredContent ?? JSON.parse(response.content[0].text);
    };
}

async function browserClient(child, profile, base) {
    const debug = join(profile, 'DevToolsActivePort');
    await waitUntil(() => child.exitCode === null && existsSync(debug), 'browser did not start');
    const [debugPort] = readFileSync(debug, 'utf8').split('\n');
    const targets = await (await fetch('http://127.0.0.1:' + debugPort + '/json/list',
        { signal: AbortSignal.timeout(4000) })).json();
    const socket = new WebSocket(targets.find(target => target.type === 'page').webSocketDebuggerUrl);
    await waitUntil(() => socket.readyState === WebSocket.OPEN, 'browser debugging connection did not open');
    const connection = calls(({ id, method, params }) => socket.send(JSON.stringify({ id, method, params })));
    socket.addEventListener('message', event => connection.receive(JSON.parse(event.data)));
    await connection.request('Page.enable');
    async function evaluate(expression) {
        const result = await connection.request('Runtime.evaluate', { expression, returnByValue: true });
        if (result.exceptionDetails) throw Error('browser could not inspect the rendered page');
        return result.result.value;
    }
    async function opened(previous) {
        return waitUntil(async () => {
            const page = await evaluate(`(() => ({
                ready: document.readyState === 'complete' && location.origin === ${JSON.stringify(base)}
                    && performance.timeOrigin !== ${previous},
                text: document.querySelector('main')?.innerText,
                outcome: document.querySelector('main [role="alert"], main .read-incomplete') ? 'degraded' : 'ok',
                refs: Array.from(document.querySelectorAll('main [data-reference], main a[href]'),
                    node => {
                        const value = node.dataset.reference || node.getAttribute('href');
                        if (!value) return '';
                        try { return decodeURIComponent(value); } catch { return value; }
                    }),
            }))()`);
            return page.ready && page.text ? page : undefined;
        }, 'browser did not render product content');
    }
    return {
        close: () => socket.close(),
        async authorize(token) {
            const response = await fetch(new URL('/auth', base), {
                method: 'POST', headers: { Origin: base }, body: new URLSearchParams({ token }),
                signal: AbortSignal.timeout(4000),
            });
            const cookie = response.headers.getSetCookie().find(value => value.startsWith('polylogue_'));
            if (!response.ok || !cookie) throw Error('isolated browser authentication failed');
            const [name, value] = cookie.split(';', 1)[0].split('=', 2);
            const admitted = await connection.request('Network.setCookie', {
                name, value, url: base, httpOnly: true, sameSite: 'Strict',
            });
            if (!admitted.success) throw Error('browser rejected the archive cookie');
        },
        async read(scenario, beforeTurn) {
            const initial = await evaluate('performance.timeOrigin');
            await connection.request('Page.navigate', { url: new URL(scenario.web, base).href });
            const first = await opened(initial);
            if (scenario.page === 2) {
                const firstOrigin = await evaluate('performance.timeOrigin');
                beforeTurn();
                const started = performance.now();
                const clicked = await evaluate(`(() => {
                    const next = document.querySelector('main a[rel="next"]');
                    if (!next || new URL(next.href).origin !== location.origin) return false;
                    next.click();
                    return true;
                })()`);
                if (!clicked) throw Error('browser has no clickable forward continuation');
                return { payload: await opened(firstOrigin), ms: elapsed(started) };
            }
            return { payload: first };
        },
    };
}

function selectReply(answer) {
    if (!['ok', 'degraded'].includes(answer?.outcome)) {
        const error = Error('request did not return an answer');
        error.kind = answer?.error?.kind ?? answer?.error?.code;
        throw error;
    }
    const reply = answer.value?.reply;
    const document = reply?.steps?.[0]?.outcome?.reply?.reply?.document;
    const rows = reply?.rows;
    const content = document?.items ?? rows;
    if (!Array.isArray(content) || content.length === 0) throw Error('answer has no content rows');
    return { content, next: document?.footer?.next, outcome: answer.outcome,
             missing: answer.missing?.length ?? 0 };
}

function* strings(value) {
    if (typeof value === 'string') yield value;
    if (value && typeof value === 'object') {
        for (const child of Object.values(value)) yield* strings(child);
    }
}

function verifyContent(scenario, payload, surface, corpus) {
    const text = surface === 'web' ? payload.text + ' ' + payload.refs.join(' ') : [...strings(payload.content)].join(' ');
    if (!normalized(text).includes(normalized(scenario.expect))) throw Error('expected content absent');
    // Compare ordered typed rows and items, never envelope timings, cursors or request IDs.
    if (surface === 'web') return digest(normalized(payload.text));
    const key = corpus + '/' + scenario.name;
    const comparable = digest(canonical(payload.content));
    const known = referenceDigests.get(key);
    if (known && known !== comparable) throw Error('typed answer differs between measured clients or builds');
    referenceDigests.set(key, comparable);
    return comparable;
}

function cache(index) {
    try {
        const result = JSON.parse(execFileSync('fincore', ['--bytes', '--json', '--output', 'RES,SIZE', index], { timeout: 5000 }));
        return result.fincore[0];
    } catch {
        return null;
    }
}

function processCounters(path) {
    if (!path) return null;
    try {
        const io = Object.fromEntries(readFileSync(join(path, 'io'), 'utf8').trim().split('\n')
            .map(line => line.split(':').map(part => part.trim())));
        const stat = readFileSync(join(path, 'stat'), 'utf8');
        const fields = stat.slice(stat.lastIndexOf(')') + 2).split(' ');
        return {
            readBytes: Number(io.read_bytes), writeBytes: Number(io.write_bytes),
            readCharacters: Number(io.rchar), writtenCharacters: Number(io.wchar),
            cpuTicks: Number(fields[11]) + Number(fields[12]),
        };
    } catch {
        return null;
    }
}

function scopeThread(pid) {
    const tasks = '/proc/' + pid + '/task';
    for (const tid of readdirSync(tasks)) {
        const path = join(tasks, tid);
        try {
            if (readFileSync(join(path, 'comm'), 'utf8').trim() === 'polylogue-scope') return path;
        } catch {
            // An unrelated worker can leave while its name is being read.
        }
    }
    return null;
}

function counterDelta(before, after) {
    if (!before || !after) return null;
    return Object.fromEntries(Object.keys(before).map(key => [key, after[key] - before[key]]));
}

async function runArm(corpus, build, surface) {
    const scratch = mkdtempSync(join(scratchParent(corpus.archive), 'pl-w-'));
    const home = join(scratch, 'a');
    const env = privateEnvironment(scratch);
    const options = { env, timeout: 15000, maxBuffer: 8 << 20 };
    let daemon, mcp, chrome, web, splitScratch, runtime;
    try {
        runtime = mkdtempSync(join(process.env.XDG_RUNTIME_DIR || '/tmp', 'pl-w-'));
        env.XDG_RUNTIME_DIR = runtime;
        // Only take a copy while the native writer lock is free. Reflinks give
        // the benchmark a private store and distinct page-cache identities.
        mkdirSync(home, { mode: 0o700 });
        const flags = execFileSync('lsattr', ['-d', '--', corpus.archive], options).toString().split(' ')[0];
        if (flags.includes('C')) execFileSync('chattr', ['+C', '--', home], options);
        const sourceIndex = join(corpus.archive, 'index');
        const indexParent = scratchParent(realpathSync(sourceIndex));
        if (indexParent !== scratchParent(corpus.archive)) {
            splitScratch = mkdtempSync(join(indexParent, 'pl-i-'));
            symlinkSync(splitScratch, join(home, 'index'));
        } else {
            mkdirSync(join(home, 'index'), { mode: 0o700 });
        }
        const privateIndex = splitScratch || join(home, 'index');
        const indexFlags = execFileSync('lsattr', ['-d', '--', realpathSync(sourceIndex)], options).toString().split(' ')[0];
        if (indexFlags.includes('C')) execFileSync('chattr', ['+C', '--', privateIndex], options);
        try {
            // The source lock covers both copies, including a separately mounted or linked index.
            execFileSync('flock', ['--shared', '--nonblock', join(corpus.archive, 'lock'),
                'sh', '-ec', 'source_index=$1; target_index=$2; home=$3; shift 3; cp -a --reflink=always -- "$@" "$home"; cp -a --reflink=always -- "$source_index/." "$target_index"',
                'copy-archive', sourceIndex, privateIndex, home,
                ...readdirSync(corpus.archive).filter(name => name !== 'index').map(name => join(corpus.archive, name))],
                { ...options, stdio: 'pipe', timeout: 45000 });
        } catch (error) {
            throw Error('could not reflink the sealed archive: ' + error.stderr?.toString().split('\n')[0]);
        }
        for (const directory of [join(home, 'archive'), privateIndex]) {
            for (const file of readdirSync(directory, { recursive: true })) {
                if (file.endsWith('.db-shm')) rmSync(join(directory, file));
            }
        }
        const index = join(home, 'index', 'index.db');
        const indexWal = join(home, 'index', 'index.db-wal');
        const beforeStart = { index: cache(index), wal: existsSync(indexWal) && cache(indexWal) };
        const segments = join(home, 'archive', 'segments');
        const segmentBytes = readdirSync(segments, { withFileTypes: true })
            .filter(entry => entry.isFile()).reduce((total, entry) => total + statSync(join(segments, entry.name)).size, 0);
        const shared = ['--archive', home];
        const listen = surface === 'web' ? await port() : null;
        const base = 'http://127.0.0.1:' + listen;
        const tokenFile = join(scratch, 'browser-token');
        const token = listen ? randomBytes(32).toString('hex') : null;
        let clientSetupMs = 0;
        if (listen) {
            const began = performance.now();
            writeFileSync(tokenFile, token, { flag: 'wx', mode: 0o600 });
            const profile = join(scratch, 'browser');
            chrome = spawn(browser, ['--headless=new', '--no-first-run', '--no-default-browser-check',
                '--disable-background-networking', '--remote-debugging-address=127.0.0.1', '--remote-debugging-port=0',
                '--user-data-dir=' + profile, 'about:blank'], { env, stdio: 'ignore' });
            web = await browserClient(chrome, profile, base);
            clientSetupMs += elapsed(began);
        }
        const started = performance.now();
        daemon = spawn(build.path, [...shared, 'daemon', '--no-sources',
            ...(listen ? ['--listen', '127.0.0.1:' + listen, '--auth-token-file', tokenFile] : [])],
            { env, stdio: 'ignore' });
        await waitUntil(() => {
            if (daemon.exitCode !== null || daemon.signalCode) {
                throw Error(`isolated daemon exited before opening its socket (${daemon.signalCode ?? daemon.exitCode})`);
            }
            const sockets = join(runtime, 'polylogue');
            return existsSync(sockets) && readdirSync(sockets)
                .some(name => existsSync(join(sockets, name, 'daemon.sock')));
        }, 'isolated daemon did not open its socket within 120 s', 120000);
        const startupMs = elapsed(started);
        const processPath = '/proc/' + daemon.pid;
        const scope = scopeThread(daemon.pid);
        const counters = () => ({ daemon: processCounters(processPath), scope: processCounters(scope) });
        const initialCounters = counters();
        if (web) {
            const began = performance.now();
            await waitUntil(async () => {
                try {
                    const probe = await fetch(new URL('/auth', base), { signal: AbortSignal.timeout(500) });
                    await probe.body?.cancel();
                    return probe.ok;
                } catch {
                    return false;
                }
            }, 'isolated HTTP listener did not become ready');
            await web.authorize(token);
            clientSetupMs += elapsed(began);
        }
        let tool;
        if (surface === 'mcp') {
            const began = performance.now();
            mcp = spawn(build.path, ['mcp', ...shared], { env, stdio: ['pipe', 'pipe', 'ignore'] });
            tool = await mcpClient(mcp);
            clientSetupMs = elapsed(began);
        }

        async function cli(selection, steps, cursor) {
            const result = await command(build.path, [...shared, '--json', selection,
                ...(steps ? ['read', '--budget', String(steps[0].budget)] : []),
                ...(cursor ? ['--cursor', cursor] : [])], options).catch(error => {
                    if ([1, 5, 7].includes(error.code) && error.stdout) return error;
                    throw Error('CLI request failed: exit ' + error.code);
                });
            return JSON.parse(result.stdout);
        }

        const arm = { corpus: corpus.name, build: build.name, surface, startupMs, beforeStart,
                      clientSetupMs, segmentBytes,
                      scopeThread: scope ? 'polylogue-scope' : null, initialCounters,
                      indexBytes: statSync(index).size,
                      indexWalBytes: existsSync(indexWal) ? statSync(indexWal).size : 0, cases: [] };
        report.results.push(arm);
        for (const scenario of corpus.scenarios) {
            const budgetMs = surface === 'web' ? scenario.webBudgetMs ?? scenario.budgetMs : scenario.budgetMs;
            const result = { name: scenario.name, budgetMs, samples: [] };
            arm.cases.push(result);
            const steps = scenario.kind === 'read' ? [{ verb: 'read', budget: scenario.tokens ?? 4000 }] : undefined;
            for (let round = 0; round <= Number(warmCount); round++) {
                let io = counters();
                let started = performance.now();
                try {
                    let payload, measured;
                    if (web) {
                        ({ payload, ms: measured } = await web.read(scenario, () => { io = counters(); }));
                    } else {
                        const args = { selection: scenario.selection, ...(steps ? { steps } : {}) };
                        const request = () => tool ? tool(args) : cli(args.selection, args.steps);
                        payload = selectReply(await request());
                        if (scenario.page === 2) {
                            const next = payload.next?.arguments;
                            const cursor = next?.steps?.[0]?.cursor;
                            if (!cursor) throw Error('first page returned no continuation');
                            io = counters();
                            started = performance.now();
                            payload = selectReply(await (tool ? tool(next) : cli(args.selection, args.steps, cursor)));
                        }
                    }
                    const ms = measured ?? elapsed(started);
                    const after = counters();
                    const hash = verifyContent(scenario, payload, surface, corpus.name);
                    result.samples.push({ ms, hash, outcome: payload.outcome, round,
                        records: payload.content?.length, renderedReferences: payload.refs?.length,
                        missing: payload.missing,
                        daemonIO: counterDelta(io.daemon, after.daemon),
                        scopeIO: counterDelta(io.scope, after.scope) });
                } catch (error) {
                    const took = elapsed(started);
                    const after = counters();
                    result.samples.push({ ms: took, error: error.message, errorKind: error.kind,
                        round, daemonIO: counterDelta(io.daemon, after.daemon),
                        scopeIO: counterDelta(io.scope, after.scope) });
                }
                if (result.samples.length >= 2 && result.samples.slice(-2).every(sample => sample.error)) break;
            }
            const attempts = result.samples.filter(row => row.round > 0);
            const warm = attempts.filter(row => !row.error).map(row => row.ms).sort((a, b) => a - b);
            const complete = warm.length === report.repetitions;
            result.warmAttempts = attempts.length;
            result.warmVerified = warm.length;
            result.warmP50Ms = complete ? warm[Math.ceil(warm.length * 0.50) - 1] : null;
            result.warmP95Ms = complete ? warm[Math.ceil(warm.length * 0.95) - 1] : null;
            result.warmMisses = attempts.filter(row => row.error || row.ms > budgetMs).length;
            result.firstProcessRequest = arm.cases.length === 1 && scenario.page !== 2;
        }
        const finalCounters = counters();
        arm.daemonIO = counterDelta(initialCounters.daemon, finalCounters.daemon);
        arm.scopeIO = counterDelta(initialCounters.scope, finalCounters.scope);
        try {
            const status = await command(build.path, [...shared, 'status', '--log', '--json'], options).catch(error => {
                if (error.code === 5 && error.stdout) return error;
                throw error;
            });
            const value = JSON.parse(status.stdout).value;
            arm.scopeStatements = value.slow_statements?.filter(row => row.thread === 'polylogue-scope')
                .map(row => ({ sqlDigest: digest(row.sql), count: row.count, elapsedSeconds: row.seconds,
                               longestSeconds: row.longest_seconds, operation: row.operation }));
            arm.statusFigures = value.answers_from?.kind;
        } catch {
            arm.statusFigures = null;
        }
    } finally {
        web?.close();
        await stop(mcp);
        await stop(chrome);
        await stop(daemon);
        rmSync(scratch, { recursive: true, force: true });
        if (splitScratch) rmSync(splitScratch, { recursive: true, force: true });
        if (runtime) rmSync(runtime, { recursive: true, force: true });
    }
}

try {
    if (!Number.isSafeInteger(report.repetitions) || report.repetitions < 1) {
        throw Error('at least one measured warm request is required');
    }
    const manifest = JSON.parse(readFileSync(manifestFile, 'utf8'));
    report.clockTicksPerSecond = Number(execFileSync('getconf', ['CLK_TCK'], { timeout: 5000 }).toString());
    const builds = buildArguments.map(value => {
        const split = value.indexOf('=');
        if (split < 1) throw Error('build must be LABEL=PATH');
        const path = realpathSync(value.slice(split + 1));
        const version = execFileSync(path, ['--version'], { encoding: 'utf8' }).trim();
        return { name: value.slice(0, split), path, version };
    });
    if (builds.length !== 2 || builds[0].name === builds[1].name) throw Error('two distinctly named builds are required');
    if (manifest.corpora?.length !== 2) throw Error('two differently sized sealed corpora are required');
    const footprints = manifest.corpora.map(corpus => {
        const index = join(realpathSync(corpus.archive), 'index', 'index.db');
        return statSync(index).size + (existsSync(index + '-wal') ? statSync(index + '-wal').size : 0);
    });
    if (footprints[0] === footprints[1] || manifest.corpora[0].name === manifest.corpora[1].name) {
        throw Error('corpora need distinct names and index footprints');
    }
    report.builds = builds;
    for (const corpus of manifest.corpora) {
        corpus.archive = realpathSync(corpus.archive);
        if (!corpus.scenarios?.length || new Set(corpus.scenarios.map(s => s.name)).size !== corpus.scenarios.length) {
            throw Error('a corpus needs uniquely named scenarios');
        }
        for (const scenario of corpus.scenarios) {
            if (!scenario.expect || !scenario.selection || !scenario.web?.startsWith('/') ||
                scenario.web.startsWith('//') || !Number.isFinite(scenario.budgetMs)) {
                throw Error('scenario must provide an exact witness, selection, browser path and budget');
            }
        }
        for (const surface of ['cli', 'mcp', 'web']) {
            for (const build of builds) {
                try {
                    await runArm(corpus, build, surface);
                } catch (error) {
                    report.failures.push({ corpus: corpus.name, build: build.name, surface, error: error.message });
                }
            }
        }
    }
} catch (error) {
    report.failures.push({ error: error.message });
}
writeFileSync(join(outDir, 'result.json'), JSON.stringify(report, null, 2) + '\n', { flag: 'wx', mode: 0o600 });
if (report.failures.length || report.results.some(arm => arm.cases.some(item => item.samples.some(sample => sample.error)))) {
    process.exitCode = 1;
}
