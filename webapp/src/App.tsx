import { useCallback, useEffect, useState } from 'react'
import { AudioLines, Database, Download, FlaskConical, Info, Trash2 } from 'lucide-react'
import ListenScreen, { type Preset } from './components/ListenScreen'
import ParticleStage from './components/ParticleStage'
import { deleteRecord, download, loadRecords, toJsonl, type RunRecord } from './records'
import { PLATE_ZETA } from './listen/modalPlate'

// ============================================================================
// PhysiCymatics — 音を聴かせると、その音の波形そのものが板や水を動かす。
// Rendering-honesty (CLAUDE.md §7): every picture is read from computed state.
// ============================================================================

const TIER_TEXT = { TIER1: '板・粒ごとの力学', TIER2: '水・波の方程式' }
const RESULT_LABEL: Record<string, [string, (v: number) => string]> = {
  physics_s: ['計算した時間', (v) => `${v.toFixed(1)}秒`],
  grains_left: ['残った砂', (v) => `${v}粒`],
  peak_at_s: ['最も揺れた時刻', (v) => `${v.toFixed(1)}秒`],
  peak_mode_hz: ['そのときのモード', (v) => `${v.toFixed(0)}Hz`],
  peak_height_m: ['いちばん高い波', (v) => `${(v * 1e6).toFixed(1)}µm`],
  wavelength_mm: ['波の間隔', (v) => `${v.toFixed(1)}mm`],
  response_hz: ['水の揺れ(終わり)', (v) => `${v.toFixed(1)}Hz`],
  end_angle_deg: ['2方向の角度(終わり)', (v) => `${v.toFixed(0)}°`],
  around_count: ['1周のくり返し(終わり)', (v) => (v ? `${v}回` : '同心円')],
  mic_dropped_s: ['聞き逃し', (v) => `${v.toFixed(1)}秒`],
}

const RecordsScreen = ({ onLoad }: { onLoad: (r: RunRecord) => void }) => {
  const [rows, setRows] = useState<RunRecord[]>(loadRecords)
  // The run just left is filed in the same commit that opens this screen.
  useEffect(() => { const id = setTimeout(() => setRows(loadRecords()), 0); return () => clearTimeout(id) }, [])
  return (
    <div className="flex flex-col h-full p-5 overflow-y-auto scroll-hide font-ui">
      <div className="flex justify-between items-center mb-1">
        <h1 className="text-xl font-bold">記録ルーム</h1>
        {rows.length > 0 && (
          <button onClick={() => download('physicymatics-records.jsonl', toJsonl(rows))}
            className="min-h-[40px] px-3 rounded border border-[var(--hair)] text-[12px] flex items-center gap-1.5"><Download size={14} /> 全部書き出す</button>
        )}
      </div>
      <p className="text-[12px] text-[var(--text2)] mb-4">この端末で1秒以上計算した実行が、自動でここに残ります。</p>
      {rows.length === 0 && <p className="text-sm text-[var(--text2)] mt-8 text-center">まだ記録がありません。「聴かせる」で音を鳴らすと、ここに残ります。</p>}
      <ul className="flex flex-col gap-3">
        {rows.map((r) => (
          <li key={r.run_id} className="bg-[var(--plate)] p-4 rounded border border-[var(--hair)] flex flex-col gap-2">
            <div className="flex justify-between gap-2 text-sm"><span className="break-all">{r.summary}</span>
              <span className="text-[11px] font-mono text-[var(--text2)] shrink-0">{new Date(r.ts).toLocaleString('ja-JP', { month: 'numeric', day: 'numeric', hour: '2-digit', minute: '2-digit' })}</span></div>
            <div className="text-[11px] text-[var(--text2)] font-mono">
              {r.tier} {TIER_TEXT[r.tier] ?? ''}{r.settings.media === 'water' && `${r.settings.dish_d_m ? `・丸い皿${(r.settings.dish_d_m * 100).toFixed(0)}cm` : '・壁なし'}${r.settings.film ? '・膜あり' : '・膜なし'}`}・seed {r.settings.seed}{r.settings.continued_from_s !== undefined && `・${r.settings.continued_from_s.toFixed(1)}秒からの続き`}{r.changes.length > 0 && `・途中の変更 ${r.changes.length}回`}
            </div>
            <dl className="grid grid-cols-2 gap-x-3 gap-y-1 text-[12px]">
              {Object.entries(r.result).filter(([k, v]) => v !== null && RESULT_LABEL[k] && !(k === 'mic_dropped_s' && !v)).map(([k, v]) => (
                <div key={k} className="flex justify-between gap-2"><dt className="text-[var(--text2)]">{RESULT_LABEL[k][0]}</dt><dd className="font-mono">{RESULT_LABEL[k][1](v as number)}{k === 'end_angle_deg' && !r.result.end_angle_settled && '（未確定）'}</dd></div>
              ))}
            </dl>
            {r.result.long_waves_from_s != null && <p className="text-[12px] text-[var(--signal)]">{(r.result.long_waves_from_s as number).toFixed(1)}秒から長い波が育っていました（見る範囲の大きさに左右されるので、それ以降の値と形は信頼できません）</p>}
            {r.result.broken === 1 && <p className="text-[12px] text-[var(--signal)]">波の傾きが45°を超えて停止（計算の範囲外）。上の値は目安になりません</p>}
            <div className="flex gap-2 mt-1">
              <button onClick={() => onLoad(r)} className="flex-1 min-h-[40px] rounded border border-[var(--hair)] text-[13px]">この設定で始める</button>
              <button aria-label="この記録を消す" onClick={() => { deleteRecord(r.run_id); setRows(loadRecords()) }}
                className="w-11 min-h-[40px] rounded border border-[var(--hair)] flex items-center justify-center text-[var(--text2)]"><Trash2 size={15} /></button>
            </div>
          </li>
        ))}
      </ul>
    </div>
  )
}

const H = ({ children }: { children: string }) => <h2 className="text-[var(--text)] font-bold text-base mt-6 mb-2">{children}</h2>
const DisciplineScreen = () => (
  <div className="h-full p-5 overflow-y-auto scroll-hide font-ui text-sm leading-relaxed text-[var(--text2)]">
    <h1 className="text-xl font-bold text-[var(--text)]">規律と、確かめたこと</h1>
    <H>音から模様まで</H>
    <p>音の波形（1秒に48,000個の数）を、そのまま板を押す力、または皿の上下の加速度として方程式に入れます。模様の名前や「節に集まれ」という指示はどこにもありません。何も起きない音なら、何も起きません。</p>
    <H>約束</H>
    <ul className="list-disc pl-5 space-y-1">
      <li>特定の周波数を優遇しません。吸い付くつまみもありません。</li>
      <li>見た目のために動きを誇張したり、なめらかに直したりしません。</li>
      <li>計算が間に合わないときは、間引かずに遅く表示し、そう書きます。マイクだけは待てないので、聞き逃した長さを表示します。</li>
    </ul>
    <H>照合した結果</H>
    <ul className="list-disc pl-5 space-y-1">
      <li>板の揺れ：別の解き方（行列指数関数とベッセル関数）と、誤差1000万分の1未満で一致。</li>
      <li>砂粒の道すじ：別に書いた参照計算と、0.1秒・最大15回の衝突のあとも100万分の1mmの桁で一致（強く跳ねる場合・細かい刻み）。アプリで使う刻みでは、横のずれが0.1mm以内。</li>
      <li>152Hzで砂が輪に集まる速さと濃さ：最初の検証実験（c002）と同じ条件にすると、ほぼ同じ値を再現（濃さ3.02倍、c002は3.03倍）。アプリでは、c002が仮定した「弱く跳ねた砂は止まる」という決まりを外しています。輪は同じ場所にできますが、濃さは約6倍、縁から落ちる砂は約44%（c002は24%）です。</li>
      <li>水が波立ち始める強さ：5つの高さの音で、既存の検証値（c003）と0.5%以内で一致。</li>
      <li>水の波の式：検証済みの計算（c005）と、誤差10万分の1未満で一致。</li>
      <li>丸い皿の水：別に書いた参照計算（c008）と、細かい刻みで1億分の1未満、アプリの刻みと格子では0.2%で一致（アプリが止まる限界の2倍急な波で）。参照計算のほうは、近似を使わない解き方とも比べ、波が低いほど差が消えることを確かめました。</li>
    </ul>
    <p className="mt-2">これは「式を正しく解けている」ことの確認です。</p>
    <H>公表された実験と比べた結果</H>
    <ul className="list-disc pl-5 space-y-1">
      <li>薄いアルミの円板のいちばん低い音：測定値と約1%以内で一致（材料の硬さの値の幅も同じくらい）。銀の円板の2つの音の比：0.8%以内。</li>
      <li>水が波立ち始める強さ：理想のきれいな水の計算では、実験の1.9〜5.4分の1で波立ってしまい、弱すぎました。表面の薄い膜を入れると、測定値は計算の0.6〜1.7倍です（4つの研究・12点）。洗剤のような物質を入れた水の測定（6点）は0.3〜2.5倍で、合わないものがあります。</li>
      <li>比べて説明できなかった測定：ある研究の低い音（10〜35Hz・7点）は、膜なしの計算よりさらに4〜46分の1の強さで波立ったとしています。上の数には入れていません。</li>
      <li>丸い皿の水が揺れる速さ：水のふちが壁に貼りつくとした計算は、2つの研究室で測った18の値と−3.4〜＋1.3%で一致。ふちが自由にすべるとした計算は7〜17%低く、合いませんでした。もう1つの研究（水より粘る液体・浅い皿）では4〜9%高く出て、合っていません。こちらは、ふちがすべる計算のほうがよく合います（3%以内）。</li>
      <li>丸い皿で波が弱まる速さ：膜のない水で、計算は、ほかの研究者の厳密な計算と2%以内で一致（9点）。測定値は計算の1.0〜1.3倍でした。皿の中で波立ち始める強さは、比べられる公表値が見つかっていません。</li>
      <li>波の弱まる速さ：薄い膜を入れた計算は、直接測った値と15%以内で一致（6点）。</li>
      <li>90Hzの水：実験と同じ、直角に交わる波になりました（種と見る広さを変えた5回とも）。40Hzは5回中4回でした。</li>
    </ul>
    <p className="mt-2">比べたのは他の研究者の測定です。このアプリの大きさの板や、ご自分の皿・スピーカーで測った値との比較は、まだこれからです。</p>
    <H>まだ本物と違うところ（正直な床）</H>
    <ul className="list-disc pl-5 space-y-1">
      <li>「音が押す力」「皿を揺らす強さ」はつまみで決める設定値です。スピーカーごとの実測ではありません。</li>
      <li>板の響きの長さ（減衰 ζ={PLATE_ZETA}）は未測定の仮の値です。公表された裸の金属円板の値（0.00005〜0.0006）より大きめです。</li>
      <li>砂は点として扱い、反発係数0.75・横すべり係数0.8は仮定です。粒どうしの衝突、転がり、空気の流れ、砂の重さで板が変わる効果は入っていません。</li>
      <li>研究中の計算では、転がる球は細長い粒と違う集まり方をしました。砂の形の影響はまだ確定していません。</li>
      <li>強く押すと砂の一部は中央にも残ります。使っている砂の式の性質で、実物で同じになるかは未確認です。</li>
      <li>板の振動は4.6kHzまでのモードで計算しています。板全体が動く分は含みません。</li>
      <li>「ふつうの水」の膜は、まったく伸び縮みしない極限の式です。実物は汚れの量で変わり、波立つ強さは2倍か、それ以上ずれることがあります。</li>
      <li>水面には、はじめから高さ0.1µmほどの不規則なさざ波を入れています（実物の水面にもある乱れの代わり）。波が見え始める時刻や、向きの決まり方はこれに左右されます。</li>
      <li>波の向きの組み合わせは、440Hzのような細かい波で正方形になることだけ確かめてあります。低い音では「未確定」と表示します。</li>
      <li>水を長く揺らし続けると、1つの波が2つの遅い波に分かれ、長い波が育ちます（膜なしの60Hzでは強さと種により20秒〜2分ほど。膜ありでは30〜40秒の計算では起きていません）。見る範囲に数個しか入らない波なので、そこから先の形は信頼できません。そのときは画面と記録に出します。</li>
      <li>丸い皿では、水のふちは壁に貼りついたまま動かないとしています。強く揺らすと実物のふちは動きます。水と壁の角度62°は、ガラスで測られた値を借りた仮定です。皿の内側はまっすぐ立った円筒とし、たわみや傾き、しぶきは入っていません。</li>
      <li>丸い皿で勝つ形は、皿の大きさや水の量のわずかな違いで変わります。画面の形が、お手元の皿でもそのまま出るとは限りません。</li>
      <li>水の式は、低い波を前提にした近似です。高い波では、いちばん高い点の値が1割ほど変わり得ます（揺れ全体の大きさは60Hzの例で1%以内）。</li>
      <li>「壁のない広い水面」は、正方形の繰り返しです。皿の縁の波やしぶきは含みません。波の向きは、格子の都合で飛び飛びの角度になります。</li>
    </ul>
    <H>もとの理論</H>
    <p className="text-[12px]">Kirchhoff–Love 板理論／Leissa NASA SP-160／Benjamin &amp; Ursell 1954／Kumar &amp; Tuckerman 1994／Zhang &amp; Viñals JFM 336 (1997)／Chen &amp; Viñals PRE 60, 559</p>
  </div>
)

const Onboarding = ({ onDismiss }: { onDismiss: () => void }) => (
  <div role="dialog" aria-modal="true" aria-labelledby="ob" className="absolute inset-0 z-50 bg-[var(--void)]/95 flex items-center justify-center p-6">
    <div className="max-w-sm w-full flex flex-col gap-5 font-ui">
      <h1 id="ob" className="font-bold text-2xl">PhysiCymatics</h1>
      <p className="text-[15px] leading-relaxed">音を聴かせると、その音が鋼の板や水を揺らしたとき何が起きるかを、物理の方程式で計算して見せます。</p>
      <p className="text-[14px] leading-relaxed text-[var(--text2)]">模様は描き足しません。小さすぎる音や、板に合わない高さの音では、何も起きないのが正しい答えです。</p>
      <button autoFocus onClick={onDismiss} className="min-h-[48px] bg-[var(--signal)] text-[#1a1206] font-bold rounded">はじめる</button>
    </div>
  </div>
)

const OB_KEY = 'physicymatics.seen.v1'
const seen = () => { try { return localStorage.getItem(OB_KEY) === '1' } catch { return false } }
const TABS = [
  { id: 'listen', icon: AudioLines, label: '聴かせる' },
  { id: 'bench', icon: FlaskConical, label: '検証台' },
  { id: 'records', icon: Database, label: '記録' },
  { id: 'discipline', icon: Info, label: '規律' },
] as const
type Tab = (typeof TABS)[number]['id']

export default function App() {
  const [tab, setTab] = useState<Tab>('listen')
  const [intro, setIntro] = useState(() => !seen())
  const [preset, setPreset] = useState<Preset | null>(null)
  const load = useCallback((r: RunRecord) => { setPreset({ settings: r.settings, partial: r.changes.length > 0 || r.settings.continued_from_s !== undefined, nonce: Date.now() }); setTab('listen') }, [])
  useEffect(() => { document.title = 'PhysiCymatics — 音で動く板と水' }, [])
  return (
    <div className="w-full h-[100dvh] bg-black flex justify-center">
      <div className="w-full max-w-[480px] h-full bg-[var(--void)] relative overflow-hidden flex flex-col">
        {intro && <Onboarding onDismiss={() => { try { localStorage.setItem(OB_KEY, '1') } catch { /* private mode */ } setIntro(false) }} />}
        <main className="flex-1 min-h-0 relative">
          {/* kept mounted so that the sand and the water survive a look at the other tabs */}
          <div className={tab === 'listen' ? 'h-full' : 'hidden'}><ListenScreen preset={preset} active={tab === 'listen'} /></div>
          {tab === 'bench' && <ParticleStage seed0={12345} />}
          {tab === 'records' && <RecordsScreen onLoad={load} />}
          {tab === 'discipline' && <DisciplineScreen />}
        </main>
        <nav className="bg-[var(--void)] border-t border-[var(--hair)] flex" style={{ paddingBottom: 'env(safe-area-inset-bottom)' }}>
          {TABS.map(({ id, icon: Icon, label }) => (
            <button key={id} onClick={() => setTab(id)} aria-current={tab === id ? 'page' : undefined}
              className={`flex-1 min-h-[56px] flex flex-col items-center justify-center gap-1 ${tab === id ? 'text-[var(--signal)]' : 'text-[var(--text2)]'}`}>
              <Icon size={20} /><span className="text-[11px] font-ui">{label}</span>
            </button>
          ))}
        </nav>
      </div>
    </div>
  )
}
