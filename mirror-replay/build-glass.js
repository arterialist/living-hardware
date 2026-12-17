// One file, no web server. Inflate and verify the recording on selection.
import { build } from 'esbuild'
import { readFile, open } from 'node:fs/promises'
import { createHash } from 'node:crypto'
import { gzipSync } from 'node:zlib'
import { join } from 'node:path'

const [folder, output] = process.argv.slice(2)
if (!folder || !output) throw new Error('Use node build-glass.js data/ replay.html')
const file = name => readFile(new URL(name, import.meta.url), 'utf8')
const data = name => readFile(join(folder,name+'.json'))
const manifest = JSON.parse(await data('manifest'))
const assets = '../assets/trs_so_arm100/'
const license = (await Promise.all([
  'node_modules/three/LICENSE','node_modules/@fontsource-variable/dm-sans/LICENSE',
  'node_modules/@fontsource-variable/newsreader/LICENSE',assets+'README.md',assets+'LICENSE',
].map(file))).join('\n\n')
const {outputFiles} = await build({
  entryPoints:['glass.js'],bundle:true,write:false,format:'iife',
  minify:true,target:['chrome112','firefox115','safari16.4'],
  loader:{'.woff2':'dataurl'},outfile:'memory.js',
})
const bundled = suffix => outputFiles.find(f=>f.path.endsWith(suffix)).text
const escape = text => text.replaceAll('&','&amp;').replaceAll('<','&lt;')
const [head,tail]=(await file('glass.html'))
  .replace('%%CSS%%', () => bundled('.css'))
  .replace('%%LEGAL%%', () => escape(license))
  .replace('%%JS%%', () => bundled('.js').replace(/<\/script/gi, '<\\/script'))
  .split('%%DATA%%')
if(!tail)throw Error('Missing payload section')
const target=await open(output,'wx')
try {
  await target.writeFile(head)
  for(const name of ['manifest',...manifest.files]){
    if(!/^[a-z0-9-]+$/.test(name))throw Error('Unsafe file label')
    const raw=await data(name)
    const sha=createHash('sha256').update(raw).digest('hex')
    const payload=gzipSync(raw,{level:7}).toString('base64')
    console.log(name,sha,payload.length)
    await target.writeFile('<script id="evidence-'+name+'" data-sha="'+sha+'" type="application/octet-stream">'+payload+'</script>\n')
  }
  await target.writeFile(tail)
  console.log('HTML bytes',(await target.stat()).size)
} finally {
  await target.close()
}
