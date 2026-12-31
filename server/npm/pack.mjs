// DesireeIA
// Copyright (c) 2026 Passaro Francesco Paolo
// Licensed under the MIT License - see LICENSE.

// Writes the npm packages in dist/npm: one for each program found in dist/programs, and the launcher.
//   dist/programs/<win32-x64|linux-x64|linux-arm64|darwin-arm64>/desireeia-server[.exe]
// Run it on Linux: on Windows the tar files lose the permission to run.
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.join(path.dirname(fileURLToPath(import.meta.url)), '..');
const version = /^version = "(.+)"/m.exec(fs.readFileSync(path.join(root, 'Cargo.toml'), 'utf8'))[1];
const from = path.join(root, 'dist', 'programs'), out = path.join(root, 'dist', 'npm');
const common = {
  version, license: 'MIT', author: 'Francesco Paolo Passaro',
  homepage: 'https://github.com/francescopaolopassaro/DesireeIA#readme',
  repository: { type: 'git', url: 'git+https://github.com/francescopaolopassaro/DesireeIA.git', directory: 'server' },
};
fs.rmSync(out, { recursive: true, force: true });
const pack = (dir) => execFileSync('npm', ['pack', '--pack-destination', out], { cwd: dir, stdio: ['ignore', 'inherit', 'ignore'] });

const optional = {};
for (const target of fs.readdirSync(from)) {
  const [os, cpu] = target.split('-'), name = `desireeia-server-${target}`, dir = path.join(out, name);
  const file = `desireeia-server${os === 'win32' ? '.exe' : ''}`;
  fs.mkdirSync(dir, { recursive: true });
  fs.copyFileSync(path.join(from, target, file), path.join(dir, file));
  fs.chmodSync(path.join(dir, file), 0o755);
  fs.copyFileSync(path.join(root, 'LICENSE'), path.join(dir, 'LICENSE'));
  fs.writeFileSync(path.join(dir, 'README.md'), `The DesireeIA server for ${target}. Install \`desireeia-server\` instead: it picks the right package.\n`);
  const libc = os === 'linux' ? { libc: ['glibc'] } : {};
  fs.writeFileSync(path.join(dir, 'package.json'), JSON.stringify({ name, description: `DesireeIA server for ${target}`, ...common, os: [os], cpu: [cpu], ...libc }, null, 2));
  optional[name] = version;
  pack(dir);
}
const main = path.join(out, 'desireeia-server');
fs.mkdirSync(path.join(main, 'bin'), { recursive: true });
fs.copyFileSync(path.join(root, 'npm', 'bin', 'desireeia-server.js'), path.join(main, 'bin', 'desireeia-server.js'));
for (const f of ['README.md', 'LICENSE']) fs.copyFileSync(path.join(root, f), path.join(main, f));
fs.writeFileSync(path.join(main, 'package.json'), JSON.stringify({
  name: 'desireeia-server', description: 'Local AI server: chat, users, API keys and an OpenAI-compatible API over the DesireeIA engine, in one program.',
  keywords: ['ai', 'llm', 'server', 'openai', 'gguf', 'local', 'desireeia'], ...common,
  bin: { 'desireeia-server': 'bin/desireeia-server.js' }, files: ['bin'], engines: { node: '>=18' }, optionalDependencies: optional,
}, null, 2));
pack(main);
