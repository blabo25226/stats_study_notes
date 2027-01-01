// 第2章の反例（BPE の貪欲な併合は総数を最小にしない）の総当たり。
// 使い方: rustc -O search_ch02.rs のあと  search_ch02 <併合回数k> <adj> <最小の総文字数> <最大の総文字数>
//   adj=1 は「どの語にも同じ文字が隣り合わない」コーパスに限る。
// 長さ2以上の語の集まりを、文字の名前の付け替えを除いてすべて調べる（長さ1の語は組を作らないので除く）。
// 同数の組はすべての選び方を試し、BPE に最も有利なものを取る。出力は search_ch02_output.txt。
use std::time::Instant;
type W = Vec<u16>;
fn merge(c:&[W], a:u16, b:u16, new:u16)->Vec<W>{
    c.iter().map(|w|{let mut o=Vec::with_capacity(w.len());let mut i=0;while i<w.len(){if i+1<w.len()&&w[i]==a&&w[i+1]==b{o.push(new);i+=2}else{o.push(w[i]);i+=1}}o}).collect()
}
fn counts(c:&[W])->Vec<((u16,u16),usize)>{
    let mut v:Vec<((u16,u16),usize)>=Vec::new();
    for w in c{for p in w.windows(2){let k=(p[0],p[1]);if let Some(e)=v.iter_mut().find(|e|e.0==k){e.1+=1}else{v.push((k,1))}}}
    v
}
fn total(c:&[W])->usize{c.iter().map(|w|w.len()).sum()}
fn best(c:&[W],k:u16)->usize{
    let cn=counts(c); if k==0||cn.is_empty(){return total(c)}
    cn.iter().map(|&((a,b),_)|best(&merge(c,a,b,100+k),k-1)).min().unwrap()
}
fn greedy_min(c:&[W],k:u16)->usize{
    let cn=counts(c); if k==0||cn.is_empty(){return total(c)}
    let m=cn.iter().map(|e|e.1).max().unwrap();
    cn.iter().filter(|e|e.1==m).map(|&((a,b),_)|greedy_min(&merge(c,a,b,100+k),k-1)).min().unwrap()
}
fn parts(n:usize,mx:usize,cur:&mut Vec<usize>,out:&mut Vec<Vec<usize>>){
    if n==0{out.push(cur.clone());return}
    for l in (2..=n.min(mx)).rev(){cur.push(l);parts(n-l,l,cur,out);cur.pop();}
}

#[derive(Clone,Copy)]
struct Seq{d:[u8;32],n:usize}
fn merge_f(s:&Seq,a:u8,b:u8,new:u8)->(Seq,usize){
    let mut o=Seq{d:[0;32],n:0};let mut i=0;let mut r=0;
    while i<s.n{if i+1<s.n&&s.d[i]==a&&s.d[i+1]==b{o.d[o.n]=new;i+=2;r+=1}else{o.d[o.n]=s.d[i];i+=1}o.n+=1}
    (o,r)
}
fn pairs(s:&Seq,ps:&mut [(u8,u8,u8);32])->usize{
    let mut n=0;
    for i in 0..s.n.saturating_sub(1){let a=s.d[i];let b=s.d[i+1];if a==0||b==0{continue}
        let mut f=false;for e in ps[..n].iter_mut(){if e.0==a&&e.1==b{e.2+=1;f=true;break}}
        if !f{ps[n]=(a,b,1);n+=1}}
    n
}
// max number of tokens removed by k merges
fn best_f(s:&Seq,k:u8)->usize{
    let mut ps=[(0,0,0);32];let n=pairs(s,&mut ps);if k==0{return 0}
    let mut r=0;
    for e in &ps[..n]{let (t,c)=merge_f(s,e.0,e.1,100+k);let v=c+if k>1{best_f(&t,k-1)}else{0};if v>r{r=v}}
    r
}
fn greedy_f(s:&Seq,k:u8)->usize{
    let mut ps=[(0,0,0);32];let n=pairs(s,&mut ps);if k==0||n==0{return 0}
    let m=ps[..n].iter().map(|e|e.2).max().unwrap();
    let mut r=0;
    for e in &ps[..n]{if e.2!=m{continue}let (t,c)=merge_f(s,e.0,e.1,100+k);let v=c+greedy_f(&t,k-1);if v>r{r=v}}
    r
}
struct S{lens:Vec<usize>,ws:Vec<W>,adj:bool,k:u16,cnt:u64,hit:Option<(Vec<W>,usize,usize)>}
impl S{
    fn rec(&mut self,i:usize,j:usize,m:u16){
        if self.hit.is_some(){return}
        if i==self.lens.len(){
            self.cnt+=1;
            let mut q=Seq{d:[0;32],n:0};
            for w in &self.ws{for &c in w{q.d[q.n]=c as u8+1;q.n+=1}q.n+=1}
            let g=greedy_f(&q,self.k as u8); let b=best_f(&q,self.k as u8);
            if b>g{let t=total(&self.ws);self.hit=Some((self.ws.clone(),t-g,t-b));}
            return}
        if j==self.lens[i]{
            if i>0&&self.lens[i-1]==self.lens[i]&&self.ws[i-1]>self.ws[i]{return}
            self.rec(i+1,0,m);return}
        for c in 0..=m{
            if self.adj&&j>0&&self.ws[i][j-1]==c{continue}
            self.ws[i].push(c);
            self.rec(i,j+1,if c==m{m+1}else{m});
            self.ws[i].pop();
        }
    }
}
fn main(){
    use std::sync::atomic::{AtomicUsize,AtomicU64,Ordering};
    use std::sync::Mutex;
    let a:Vec<String>=std::env::args().collect();
    let k:u16=a[1].parse().unwrap(); let adj=a[2]=="1"; let minn:usize=a[3].parse().unwrap(); let maxn:usize=a[4].parse().unwrap();
    let nt=std::thread::available_parallelism().unwrap().get().saturating_sub(2).max(1);
    let t=Instant::now();
    for n in minn..=maxn{
        let mut ps=vec![];parts(n,n,&mut vec![],&mut ps);
        let next=AtomicUsize::new(0);let cnt=AtomicU64::new(0);let hit=Mutex::new(Vec::<String>::new());
        std::thread::scope(|sc|{for _ in 0..nt{sc.spawn(||loop{
            let i=next.fetch_add(1,Ordering::SeqCst);if i>=ps.len(){break}
            let lens=ps[i].clone();
            let mut s=S{ws:vec![vec![];lens.len()],lens,adj,k,cnt:0,hit:None};
            s.rec(0,0,0);cnt.fetch_add(s.cnt,Ordering::SeqCst);
            if let Some((w,g,b))=s.hit{
                let words:Vec<String>=w.iter().map(|w|w.iter().map(|&c|(b'a'+c as u8) as char).collect()).collect();
                hit.lock().unwrap().push(format!("{:?} greedy={} best={}",words,g,b));}
        });}});
        let h=hit.lock().unwrap();
        if !h.is_empty(){println!("N={} HIT ({:.1}s)",n,t.elapsed().as_secs_f64());for x in h.iter().take(4){println!("  {}",x)}return}
        println!("N={} none ({} corpora, {:.1}s, {} threads)",n,cnt.load(Ordering::SeqCst),t.elapsed().as_secs_f64(),nt);
        if t.elapsed().as_secs()>60{println!("stop");return}
    }
}
