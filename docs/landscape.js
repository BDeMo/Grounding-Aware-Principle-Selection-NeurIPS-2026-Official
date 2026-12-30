// A schematic of principle search, independent of the measured scores below.
(() => {
  const svg = document.querySelector('#landscape');
  const reduceMotion = matchMedia('(prefers-reduced-motion: reduce)');
  const round = x => +x.toFixed(2);
  const peak = (x,y) => Math.exp(-x*x-y*y);
  function project(u, v, floor = false) {
    const h = floor ? -21 :
      179 * peak((u-.76)/.185, (v-.315)/.265)
      + 98 * peak((u-.22)/.22, (v-.22)/.23)
      + 79 * peak((u-.51)/.205, (v-.84)/.26)
      + 22 * peak((u-.91)/.27, (v-.83)/.26)
      + 12 * Math.sin(u*7+2*v) * Math.cos(v*6-2*u);
    return [round(28 + 421*u + 139*v), round(267 - 78*u + 136*v - h), h];
  }
  const xy = p => p[0]+','+p[1];
  const line = points => 'M'+points.map(xy).join('L');
  const range = (n, f) => Array.from({length:n+1}, (_,i) => f(i/n));
  const dot = (p,r,attrs) => '<circle cx="'+p[0]+'" cy="'+p[1]+'" r="'+r+'" '+attrs+'/>';
  const blue = '#214fed', orange = '#ef672b';
  function draw() {
    let s = '<defs><linearGradient id="sky" x1="0" y1="0" x2=".2" y2="1">' +
      '<stop stop-color="#628bff"/><stop offset=".45" stop-color="#dfeaff"/>' +
      '<stop offset="1" stop-color="#fff"/></linearGradient></defs>';
    // The dotted projection gives the mesh depth without coordinate axes.
    let floor = '';
    for (let i=0; i<=36; i++) {
      for (let j=0; j<=13; j++) {
        const p = project(i/36,j/13,true);
        floor += 'M'+xy(p)+'h.15';
      }
    }
    s += '<path d="'+floor+'" stroke="#9ab4fa" stroke-linecap="round" stroke-width="1.7"/>';
    for (const [u,v] of [[0,0],[1,0],[1,1],[0,1]]) {
      const a=project(u,v), b=project(u,v,true);
      s += '<path d="M'+xy(a)+'L'+xy(b)+'m-4 0h8m-4-4v8" stroke="#829adc" stroke-width="1"/>';
    }
    const rows = range(44,v=>range(70,u=>project(u,v)));
    const outline = rows[0].concat(rows.map(r=>r.at(-1)),rows.at(-1).slice().reverse(),rows.map(r=>r[0]).reverse());
    s += '<path fill="url(#sky)" opacity=".48" d="'+line(outline)+'Z"/>';
    // Paint from the back of the surface to the front, one strip at a time.
    for (let i=1; i<rows.length; i++) {
      const far=rows[i-1], near=rows[i];
      const band=line(far.concat(near.slice().reverse()))+'Z';
      const edges=near.map((p,j)=>'M'+xy(far[j])+'L'+xy(p)).join('');
      s += '<path d="'+band+'" fill="#f3f7ff" opacity=".5"/>';
      s += '<path d="'+edges+'" stroke="#507ef3" stroke-width=".8" opacity=".58"/>';
      s += '<path d="'+line(near)+'" stroke="#295aeb" stroke-width=".88" opacity="'+(.68+.25*i/44)+'"/>';
    }
    const initial = [.042,.696];
    const route = (points, main=false) => {
      const knots=[initial,...points];
      const projected=knots.map(p=>project(...p));
      let path='M'+xy(projected[0]);
      for (let i=0;i<projected.length-1;i++) {
        const a=projected[Math.max(0,i-1)], b=projected[i],
              c=projected[i+1], d=projected[Math.min(i+2,projected.length-1)];
        const handle=(p,q,r)=>xy([0,1].map(j=>round(p[j]+(q[j]-r[j])/6)));
        path+='C'+handle(b,c,a)+' '+handle(c,b,d)+' '+xy(c);
      }
      const color=main ? orange : blue;
      s+='<path d="'+path+'" stroke="#fff" stroke-width="6" opacity=".75"/>';
      s+='<path d="'+path+'" stroke="'+color+'" stroke-width="'+(main?3.6:2.5)+'" stroke-linecap="round"/>';
      projected.slice(1).forEach((p,i)=>{
        const end=i===projected.length-2;
        if(end && !main) s+=dot(p,13,'fill="'+blue+'" opacity=".12"');
        s+=dot(p,end?6:4.3,'fill="'+(end?color:'white')+'" stroke="'+(end?'white':color)+'" stroke-width="2.2"');
      });
      if (!reduceMotion.matches) {
        s+='<circle r="'+(main?'3.3':'2.6')+'" fill="white" stroke="'+color+'" stroke-width="1.2">' +
          '<animateMotion path="'+path+'" dur="'+(main?'5.8s':'7.2s')+'" repeatCount="indefinite"/></circle>';
      }
      return projected.at(-1);
    };
    route([[.095,.54],[.12,.399],[.154,.285],[.22,.216]]);
    route([[.164,.83],[.35,.935],[.5,.885],[.65,.88],[.78,.79],[.9,.72]]);
    const top=route([[.15,.63],[.27,.509],[.408,.512],[.495,.464],[.575,.393],[.661,.35],[.76,.315]],true);
    const start=project(...initial);
    function pin(p,label,isTop) {
      const color=isTop?orange:blue;
      const x=p[0], y=p[1], dx=isTop?25:-23, dy=isTop?-30:42;
      s+=dot(p,18,'fill="'+color+'" opacity=".14"');
      s+=dot(p,12,'stroke="'+color+'" stroke-width="1" fill="white" fill-opacity=".8"');
      s+=dot(p,7,'fill="'+color+'"');
      s+='<path d="M'+(x+Math.sign(dx)*10)+','+(y+Math.sign(dy)*10)+' L'+(x+dx)+','+(y+dy)+' h'+(isTop?14:-14)+'" stroke="#627491" stroke-width="1.2"/>';
      s+='<text x="'+(isTop?x+dx+22:20)+'" y="'+(y+dy+(isTop?5:22))+'" '+
        'font-family="Arial, sans-serif" font-size="16" font-weight="500" fill="#233c70" '+
        'paint-order="stroke" stroke="#f8faff" stroke-width="4">'+label+'</text>';
    }
    pin(start,'Image + prompt',false);
    pin(top,'Selected principle',true);
    svg.innerHTML=s;
  }
  draw();
  reduceMotion.addEventListener('change',draw);
})();
