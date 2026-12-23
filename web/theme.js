"use strict";
const toggle=document.getElementById("theme");
function setTheme(theme){
  document.documentElement.dataset.theme=theme;
  toggle.textContent=theme==="dark"?"Light mode":"Dark mode";
  toggle.setAttribute("aria-label",theme==="dark"?"Switch to light mode":"Switch to dark mode");
  try{localStorage.setItem("lipread-theme",theme)}catch{}
}
let theme="light";try{theme=localStorage.getItem("lipread-theme")==="dark"?"dark":"light"}catch{}
setTheme(theme);
toggle.addEventListener("click",()=>setTheme(document.documentElement.dataset.theme==="dark"?"light":"dark"));
