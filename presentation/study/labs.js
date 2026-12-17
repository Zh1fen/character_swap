const pages = [...document.querySelectorAll("section")];
const menu = document.querySelector("select");
menu.onchange=()=>location.hash=menu.value;
function refresh(){
  const i=Math.max(0,pages.findLastIndex(s=>s.getBoundingClientRect().top<180));
  menu.selectedIndex=i;
  document.querySelector("#prev").href="#p"+Math.max(1,i);
  document.querySelector("#next").href="#p"+Math.min(pages.length,i+2);
}
window.addEventListener("scroll", refresh);
refresh();
const alpha=document.querySelector("#alpha");
alpha.oninput=()=>{
 const a=Number(alpha.value)/100;
 const rgb=[244,188,51].map((v,i)=>Math.round(a*v+(1-a)*[40,92,164][i]));
 document.querySelector("#mix").style.background="rgb("+rgb+")";
 document.querySelector("#rgb").textContent="α = "+a.toFixed(2)+"　混合结果 RGB ("+rgb.join(", ")+")";
};
alpha.oninput();
const step=document.querySelector("#step");
step.oninput=()=>{
 const i=Number(step.value)-1;
 const [t,gap,x,y]=samples[i];
 document.querySelector("#cursor").setAttribute("x1",30+i*6);
 document.querySelector("#cursor").setAttribute("x2",30+i*6);
 document.querySelector("#metric").textContent="第 "+(i+1)+" 帧　踝距 "+gap.toFixed(2)+" px　躯干 "+t.toFixed(2)+" px　髋中心 ("+x+", "+y+")";
};
step.oninput();
