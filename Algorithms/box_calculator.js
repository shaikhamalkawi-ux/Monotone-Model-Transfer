/* Pure numerical helper for independent uniform box scenarios; arbitrary finite m. */
function exactBoxBounds(rows,d,e,L){
  if(!Array.isArray(rows)||rows.length===0||rows.length>2500)throw Error('Use 1–2500 rows.');
  if(!Number.isFinite(d)||!Number.isFinite(e)||d<0||e<0||!(L>=0)||!(Number.isFinite(L)||L===Infinity))throw Error('Radii and cap must be nonnegative; cap may be inf.');
  const m=rows[0].length-1;
  if(m<1||m>40||rows.some(row=>row.length!==m+1||row.some(v=>!Number.isFinite(v))))throw Error('Use y,p1,...,pm with 1–40 finite prediction columns.');
  let best=0,refit=0,fixed=0,ib=null,iw=null,iff=null;
  for(let i=0;i<rows.length;i++)for(let j=0;j<rows.length;j++){
    let dp=0,dn=0;for(let k=1;k<=m;k++){
      dp=Math.max(dp,(rows[i][k]+d)-(rows[j][k]-d));
      dn=Math.max(dn,(rows[i][k]-d)-(rows[j][k]+d));
    }
    const yi=rows[i][0],yj=rows[j][0];
    const a=Number.isFinite(L)?(yi-e-(yj+e)-L*dp)/2:dp===0?(yi-e-(yj+e))/2:-Infinity;
    const b=Number.isFinite(L)?(yi+e-(yj-e)-L*dn)/2:dn===0?(yi+e-(yj-e))/2:-Infinity;
    if(a>best){best=a;ib=[i+1,j+1,dp];}
    if(b>fixed){fixed=b;iff=[i+1,j+1,dn];}
    if(i!==j&&b>refit){refit=b;iw=[i+1,j+1,dn];}
  }
  return {best,refit,fixed,bestWitness:ib,refitWitness:iw,fixedWitness:iff,rows:rows.length,dimensions:m};
}
if(typeof module!=='undefined')module.exports={exactBoxBounds};
