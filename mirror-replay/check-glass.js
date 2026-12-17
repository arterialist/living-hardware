import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import * as T from 'three'
import { armature, attach, shellBuffers, unpack, verify } from './glass-data.js'

const file = k=>JSON.parse(readFileSync(join(process.argv[2],k+'.json'),'utf8'),unpack)
const {geometry:g,files}=file('manifest')
const mat=new T.MeshBasicMaterial({side:T.DoubleSide})
const arm=armature(g)
const meshes=attach(arm,shellBuffers(g),[mat,mat])
for (const name of files){
  const {points,...rest}=verify(g,file(name),arm,meshes)
  console.log(name,JSON.stringify(rest),'probes',points.length)
}
