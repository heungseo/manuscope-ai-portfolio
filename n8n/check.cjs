// Only run this script with a reviewed workflow. It executes local Code nodes.
const fs=require('node:fs'), assert=require('node:assert/strict');
const workflow=require('./workflow.json');
const [header,...lines]=fs.readFileSync(__dirname+'/sample.csv','utf8').trim().split(/\r?\n/);
const rows=lines.map(line=>Object.fromEntries(line.split(',').map((v,i)=>[header.split(',')[i],v])));
function run(input){
 let items=input.map(json=>({json}));
 for(const n of workflow.nodes.slice(2)){
  const prev=items;
  items=new Function('$input',n.parameters.jsCode)({all:()=>prev});
 }
 return items[0];
}
const {json:s,binary:b}=run(rows);
const read=k=>Buffer.from(b[k].data,'base64').toString('utf8');
const csv=read('data'),html=read('report');
console.log(s);
assert.equal(csv.trim().split(/\r?\n/).length,7);
assert.match(csv,/I03,4000,200,10,100,4110,3294,-816,차이,N/);
assert.match(csv,/I04,50,0,0,5,45,,,미확인,N/);
assert.match(csv,/I05,5,0,0,8,-3,0,3,차이,Y/);
assert.match(csv,/I06,10,0,0,10,0,0,0,일치,N/);
assert.ok(html.includes('합성') && html.includes('-816'));
assert.deepEqual([s.일치,s.차이,s.미확인,s.음수],[2,3,1,1]);
assert.equal(run([...rows].reverse()).json.end,s.end);
assert.equal(run([{...rows[0],production:'41'},...rows.slice(1)]).json.end,s.end+1);
assert.throws(()=>run(rows.slice(1)));
assert.throws(()=>run([rows[1],...rows.slice(1)]));
assert.throws(()=>run([{...rows[0],erp:''},...rows.slice(1)]));
console.log('PASS');
