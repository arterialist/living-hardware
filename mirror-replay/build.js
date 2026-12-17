// Inline all code, typography, mesh data and licenses. No HTTP server at playback.
import { build } from 'esbuild'
import { readFile, writeFile } from 'node:fs/promises'
import { createHash } from 'node:crypto'
import { gzipSync } from 'node:zlib'

const [source, output, motion] = process.argv.slice(2)
if (!source || !output) throw new Error('Use npm run pack -- path/to/data.json path/to/replay.html')
const file = name => readFile(new URL(name, import.meta.url), 'utf8')
let data = await readFile(source)
if (motion) {
  const report = await readFile(motion)
  const obs = JSON.parse(report)
  const records = JSON.parse(data)
  if(!records.study || obs.source!==records.study.digest || obs.rules[1]!=='entries')
    throw new Error('Mismatched supplementary observer')
  records.motion = { sha:createHash('sha256').update(report).digest('hex'),
    rows:obs.seconds.map(t=>[t,obs.scores.fresh[t].entries]) }
  for(const [seconds,s] of records.motion.rows){
    if(![seconds,s.live,s.tape,s.ties,s.both].every(Number.isFinite)||
      s.live+s.tape+s.ties!==2*records.study.births)
      throw new Error('Wrong number of observer decisions')
  }
  data=Buffer.from(JSON.stringify(records))
}
const hash = createHash('sha256').update(data).digest('hex')
const assets = '../assets/trs_so_arm100/'
const license = (await Promise.all([
  'node_modules/three/LICENSE', 'node_modules/@fontsource-variable/dm-sans/LICENSE',
  'node_modules/@fontsource-variable/newsreader/LICENSE', assets+'README.md', assets+'LICENSE',
].map(file))).join('\n\n')
const { outputFiles } = await build({
  entryPoints: ['viewer.js'], bundle: true, write: false, format: 'iife',
  minify: true, target: ['chrome112', 'firefox115', 'safari16.4'],
  loader: { '.woff2': 'dataurl' }, outfile: 'memory.js',
})
const bundled = suffix => outputFiles.find(f => f.path.endsWith(suffix)).text
const escape = s => s.replaceAll('&','&amp;').replaceAll('<','&lt;')
const html = (await file('index.html'))
  .replace('%%CSS%%', () => bundled('.css'))
  .replace('%%SOURCE%%', hash)
  .replace('%%LEGAL%%', () => escape(license))
  .replace('%%DATA%%', () => gzipSync(data, { level: 6 }).toString('base64'))
  .replace('%%JS%%', () => bundled('.js').replace(/<\/script/gi, '<\\/script'))
await writeFile(output, html, { flag: 'wx' })
console.log('Payload SHA-256', hash, 'HTML bytes', Buffer.byteLength(html))
