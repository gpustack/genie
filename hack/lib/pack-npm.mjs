#!/usr/bin/env node
/* global process, console */
import { createHash } from 'node:crypto';
import { execFileSync } from 'node:child_process';
import {
  chmodSync,
  cpSync,
  existsSync,
  lstatSync,
  mkdirSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  writeFileSync,
} from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const PACKAGE_NAME = '@gpustack/genie';
const SEMVER_REGEX = /^[0-9]+\.[0-9]+\.[0-9]+(?:-[0-9A-Za-z.-]+)?$/;
const MACHO_ARM64_MAGIC = Buffer.from([0xcf, 0xfa, 0xed, 0xfe]);

function copyRegularFile(src, dest) {
  const stat = lstatSync(src);
  if (stat.isSymbolicLink()) {
    throw new Error(`Refusing to bundle symbolic link: ${src}`);
  }
  if (!stat.isFile()) {
    throw new Error(`Refusing to bundle non-regular file: ${src}`);
  }
  mkdirSync(dirname(dest), { recursive: true });
  cpSync(src, dest);
}

export function packNpmPackage(options = {}) {
  const repoRoot = resolve(
    options.repoRoot ?? dirname(dirname(dirname(fileURLToPath(import.meta.url)))),
  );
  const rawVersion = String(
    options.version ?? process.env.NPM_PACKAGE_VERSION ?? '0.0.0',
  ).replace(/^v/, '');
  if (!SEMVER_REGEX.test(rawVersion)) {
    throw new Error(`Invalid SemVer2 version "${rawVersion}"`);
  }

  const binaryPath = resolve(
    options.binary ?? join(repoRoot, 'target', 'release', 'genie'),
  );
  if (!existsSync(binaryPath)) {
    throw new Error(`Missing release binary: ${binaryPath}`);
  }

  const magic = readFileSync(binaryPath).subarray(0, 4);
  if (!magic.equals(MACHO_ARM64_MAGIC)) {
    throw new Error(
      `Binary magic "${magic.toString('hex')}" does not match arm64 Mach-O "${MACHO_ARM64_MAGIC.toString('hex')}"`,
    );
  }

  const repoSlug = String(
    options.repo ?? 'gpustack/genie',
  );
  const outDir = resolve(options.outDir ?? join(repoRoot, 'dist'));
  mkdirSync(outDir, { recursive: true });

  const stageRoot = mkdtempSync(join(tmpdir(), 'genie-npm-stage-'));
  try {
    const pkgDir = join(stageRoot, 'package');
    mkdirSync(join(pkgDir, 'bin'), { recursive: true });

    const manifest = {
      name: PACKAGE_NAME,
      version: rawVersion,
      description: 'Ultra-fast local LLM inference engine for Apple Silicon',
      license: 'MIT',
      type: 'module',
      os: ['darwin'],
      cpu: ['arm64'],
      repository: {
        type: 'git',
        url: `git+https://github.com/${repoSlug}.git`,
      },
      homepage: `https://github.com/${repoSlug}`,
      bugs: {
        url: `https://github.com/${repoSlug}/issues`,
      },
      engines: {
        node: '>=18',
      },
      publishConfig: {
        access: 'public',
        provenance: true,
      },
      bin: {
        genie: './bin/genie.js',
      },
      files: ['bin/', 'LICENSE', 'README.md'],
    };

    writeFileSync(
      join(pkgDir, 'package.json'),
      `${JSON.stringify(manifest, null, 2)}\n`,
      'utf8',
    );

    const binScript = [
      '#!/usr/bin/env node',
      "import { spawnSync } from 'node:child_process';",
      "import { dirname, join } from 'node:path';",
      "import { fileURLToPath } from 'node:url';",
      '',
      "if (process.platform !== 'darwin' || process.arch !== 'arm64') {",
      "  console.error(`@gpustack/genie requires macOS Apple Silicon (darwin/arm64); current host is ${process.platform}/${process.arch}.`);",
      '  process.exit(1);',
      '}',
      '',
      'const here = dirname(fileURLToPath(import.meta.url));',
      "const binary = join(here, 'genie-darwin-arm64');",
      "const result = spawnSync(binary, process.argv.slice(2), { stdio: 'inherit' });",
      'if (result.error) {',
      '  console.error(result.error.message);',
      '  process.exit(1);',
      '}',
      'if (result.signal) {',
      '  process.kill(process.pid, result.signal);',
      '}',
      'process.exit(result.status ?? 1);',
      '',
    ].join('\n');

    const launcherPath = join(pkgDir, 'bin', 'genie.js');
    writeFileSync(launcherPath, binScript, { encoding: 'utf8', mode: 0o755 });
    chmodSync(launcherPath, 0o755);

    const stagedBinary = join(pkgDir, 'bin', 'genie-darwin-arm64');
    copyRegularFile(binaryPath, stagedBinary);
    chmodSync(stagedBinary, 0o755);

    copyRegularFile(join(repoRoot, 'LICENSE'), join(pkgDir, 'LICENSE'));
    copyRegularFile(join(repoRoot, 'README.md'), join(pkgDir, 'README.md'));

    const tarballName = `gpustack-genie-${rawVersion}.tgz`;
    const tarballPath = join(outDir, tarballName);
    execFileSync('tar', ['-czf', tarballPath, '-C', stageRoot, 'package'], {
      env: { ...process.env, COPYFILE_DISABLE: '1' },
      stdio: 'pipe',
    });

    const sha256 = createHash('sha256')
      .update(readFileSync(tarballPath))
      .digest('hex');
    const sha256Path = `${tarballPath}.sha256`;
    writeFileSync(sha256Path, `${sha256}  ${tarballName}\n`, 'utf8');

    return { version: rawVersion, tarballPath, sha256Path, sha256 };
  } finally {
    rmSync(stageRoot, { recursive: true, force: true });
  }
}

function parseCliArgs(argv) {
  let version;
  let binary;
  let outDir;
  let repo;
  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    if (arg === '--version') {
      version = argv[++i];
    } else if (arg === '--binary') {
      binary = argv[++i];
    } else if (arg === '--out-dir') {
      outDir = argv[++i];
    } else if (arg === '--repo') {
      repo = argv[++i];
    } else {
      throw new Error(`Unknown flag: ${arg}`);
    }
  }
  return { version, binary, outDir, repo };
}

if (
  process.argv[1] &&
  import.meta.url === pathToFileURL(resolve(process.argv[1])).href
) {
  const args = parseCliArgs(process.argv.slice(2));
  const result = packNpmPackage(args);
  console.log(
    `Packed ${PACKAGE_NAME}@${result.version} -> ${result.tarballPath} (sha256:${result.sha256})`,
  );
}
