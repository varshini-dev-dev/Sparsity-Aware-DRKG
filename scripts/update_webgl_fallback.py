# scripts/update_webgl_fallback.py
import re

with open("18_master_dashboard.py", "r", encoding="utf-8") as f:
    content = f.read()

# Build the complete robust implementation for render_3d_force_graph
new_render_func = '''def render_3d_force_graph(graph_data: dict, focused_rank: int = 1, novelty_alpha: float = 0.005):
    """
    Render interactive WebGL 3D Force Graph with staged forward-pass neural animation,
    replay prediction controls, directional flow particles, always-visible text labels,
    orbital disease wireframe halo ring, and click-to-focus camera orbit.
    Includes comprehensive WebGL capability detection (webgl2, webgl, experimental-webgl)
    with seamless animated 2D HTML5 canvas fallback ensuring HUD, replay, and playback controls
    operate uninterrupted even in headless/software-rendered browser environments.
    """
    focused_candidate = next((n for n in graph_data['nodes'] if n['type'] == 'drug' and n.get('rank') == focused_rank), None)
    disease_node = next((n for n in graph_data['nodes'] if n['type'] == 'disease'), None)

    # Collect candidate metadata across all ranks so click-to-focus can dynamically update HUD
    candidates_meta = {}
    for n in graph_data['nodes']:
        if n['type'] == 'drug' and n.get('rank', 0) > 0:
            candidates_meta[n['rank']] = {
                "name": n['full_name'],
                "score": float(n.get('score', 0.0)),
                "margin_text": n.get('margin_text', ''),
                "safety_badge": n.get('safety_badge', '')
            }

    g_nodes = []
    for n in graph_data['nodes']:
        n_id = n['id']
        n_type = n['type']
        if n_type == "disease":
            base_color = "#E63946"
            base_val = 28
        elif n_type == "drug":
            base_color = "#00F5D4" if n.get('rank') == focused_rank else "#2A9D8F"
            base_val = 24 if n.get('rank') == focused_rank else 19
        else:
            base_color = "#457B9D"
            base_val = 14

        g_nodes.append({
            "id": n_id,
            "name": n['full_name'],
            "type": n_type,
            "val": base_val,
            "color": base_color,
            "rank": n.get('rank', 0),
            "score": float(n.get('score', 0.0)),
            "margin_text": n.get('margin_text', ''),
            "safety_badge": n.get('safety_badge', '')
        })

    g_links = []
    for e in graph_data['edges']:
        is_focused = (e.get('rank') == focused_rank)
        g_links.append({
            "source": e['source'],
            "target": e['target'],
            "name": e.get('label', ''),
            "type": e.get('type', 'physical'),
            "rank": e.get('rank', 0),
            "is_focused": is_focused,
            "color": "#00F5D4" if is_focused and e.get('type') == 'physical' else ("#D8B4FE" if is_focused else e.get('color', '#457B9D')),
            "width": 3.5 if is_focused else 1.8,
            "particles": 6 if is_focused else 3,
            "speed": 0.012 if is_focused else 0.006,
        })

    # Prepare payload for JavaScript stage coordinator
    cand_name = focused_candidate['full_name'] if focused_candidate else f"Candidate #{focused_rank}"
    cand_score = focused_candidate.get('score', 0.0) if focused_candidate else 0.0
    cand_margin = focused_candidate.get('margin_text', '') if focused_candidate else ''
    cand_safety = focused_candidate.get('safety_badge', '') if focused_candidate else ''
    dis_name = disease_node['full_name'] if disease_node else "Target Disease"
    dis_tier = graph_data.get('tier', 'LOW')
    dis_degree = graph_data.get('disease_degree', 0)

    graph_payload = {
        "nodes": g_nodes,
        "links": g_links,
        "focusedRank": focused_rank,
        "diseaseName": dis_name,
        "diseaseTier": dis_tier,
        "diseaseDegree": dis_degree,
        "candidateName": cand_name,
        "candidateScore": float(cand_score),
        "marginText": cand_margin,
        "safetyBadge": cand_safety,
        "candidatesMeta": candidates_meta,
        "noveltyAlpha": float(novelty_alpha),
        "hasPhysicalBridges": bool(graph_data.get('has_physical_bridges', False))
    }

    graph_json = json.dumps(graph_payload)

    # Read local offline 3D force graph library
    local_js_path = "assets/3d-force-graph.min.js"
    inline_js = ""
    if os.path.exists(local_js_path):
        try:
            with open(local_js_path, "r", encoding="utf-8") as f:
                inline_js = f.read()
        except Exception:
            pass

    html_3d = f"""<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8">
  <style>
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0; padding: 0; background-color: #0E1117;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", sans-serif;
      overflow: hidden; user-select: none;
    }}
    #3d-graph {{ width: 100vw; height: 650px; position: absolute; top: 0; left: 0; }}
    #fallback-canvas {{
      display: none; width: 100vw; height: 650px; position: absolute; top: 0; left: 0;
      background: radial-gradient(circle at center, #111827 0%, #070B14 100%);
      cursor: pointer;
    }}

    /* Floating Glass HUD: Neural Forward-Pass Visualizer */
    #hud-panel {{
      position: absolute; top: 14px; left: 14px; max-width: 440px;
      background: rgba(15, 23, 42, 0.88); backdrop-filter: blur(12px); -webkit-backdrop-filter: blur(12px);
      border: 1px solid rgba(255, 255, 255, 0.12); border-radius: 10px; padding: 14px 18px;
      color: #FFFFFF; z-index: 20; box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.5);
    }}
    .progress-track {{
      width: 100%; height: 4px; background: rgba(255, 255, 255, 0.1);
      border-radius: 2px; overflow: hidden; margin-bottom: 10px;
    }}
    #progress-fill {{
      height: 100%; width: 25%; background: linear-gradient(90deg, #2EC4B6, #00F5D4);
      transition: width 0.4s ease;
    }}
    #stage-badge {{
      display: inline-block; font-size: 11px; font-weight: 800; letter-spacing: 1.2px;
      text-transform: uppercase; color: #2EC4B6; margin-bottom: 4px;
    }}
    #stage-title {{
      font-size: 14px; font-weight: 700; color: #FFFFFF; margin: 0 0 6px 0;
    }}
    #stage-desc {{
      font-size: 12px; color: #CBD5E0; line-height: 1.5; margin: 0;
    }}
    #score-card {{
      display: none; margin-top: 10px; padding: 10px 12px;
      background: rgba(20, 30, 48, 0.9); border: 1px solid #2EC4B6;
      border-radius: 6px; font-size: 12px;
    }}

    /* Floating Top-Right Controls Bar */
    #controls-panel {{
      position: absolute; top: 14px; right: 14px;
      background: rgba(15, 23, 42, 0.88); backdrop-filter: blur(12px); -webkit-backdrop-filter: blur(12px);
      border: 1px solid rgba(255, 255, 255, 0.12); border-radius: 10px; padding: 8px 12px;
      display: flex; align-items: center; gap: 8px; z-index: 20;
    }}
    .hud-btn {{
      background: #1E293B; color: #E2E8F0; border: 1px solid #475569;
      padding: 6px 12px; border-radius: 6px; font-size: 12px; font-weight: 600;
      cursor: pointer; transition: all 0.2s ease; display: inline-flex; align-items: center; gap: 4px;
    }}
    .hud-btn:hover {{ background: #334155; color: #FFFFFF; border-color: #64748B; }}
    .hud-btn.primary {{
      background: #2EC4B6; color: #0F172A; border: none; font-weight: 700;
    }}
    .hud-btn.primary:hover {{ background: #00F5D4; }}

    /* Stage Quick-Jump Pills */
    #pills-row {{
      position: absolute; bottom: 14px; left: 50%; transform: translateX(-50%);
      background: rgba(15, 23, 42, 0.88); backdrop-filter: blur(12px);
      border: 1px solid rgba(255, 255, 255, 0.12); border-radius: 30px;
      padding: 6px 12px; display: flex; gap: 8px; z-index: 20;
    }}
    .stage-pill {{
      background: transparent; border: 1px solid transparent; color: #94A3B8;
      padding: 4px 10px; border-radius: 20px; font-size: 11px; font-weight: 600;
      cursor: pointer; transition: all 0.2s ease;
    }}
    .stage-pill:hover {{ color: #FFFFFF; background: rgba(255, 255, 255, 0.05); }}
    .stage-pill.active {{
      background: rgba(46, 196, 182, 0.2); color: #2EC4B6;
      border-color: #2EC4B6; font-weight: 700;
    }}

    /* Legend / Camera hint */
    #legend-box {{
      position: absolute; bottom: 14px; left: 14px; color: #94A3B8; font-size: 11px;
      background: rgba(15, 23, 42, 0.7); padding: 6px 10px; border-radius: 6px;
      border: 1px solid rgba(255, 255, 255, 0.05); pointer-events: none; z-index: 10;
    }}

    /* 2D HTML Text Sprite Overlay for Guaranteed Crisp Labels */
    #labels-container {{
      position: absolute; top: 0; left: 0; width: 100%; height: 100%;
      pointer-events: none; z-index: 15; overflow: hidden;
    }}
    .node-text-sprite {{
      position: absolute; transform: translate(-50%, -100%);
      padding: 2px 7px; border-radius: 4px; font-size: 11px; font-weight: 600;
      white-space: nowrap; pointer-events: none; transition: opacity 0.2s ease, transform 0.15s ease;
      box-shadow: 0 2px 8px rgba(0, 0, 0, 0.6);
    }}
    .node-text-sprite.disease {{
      background: rgba(230, 57, 70, 0.92); color: #FFFFFF;
      border: 1px solid #FF6B6B; font-weight: 700; font-size: 11.5px;
    }}
    .node-text-sprite.focused {{
      background: rgba(0, 245, 212, 0.92); color: #0B132B;
      border: 1px solid #5DFDCB; font-weight: 700; font-size: 11.5px;
    }}
    .node-text-sprite.other-drug {{
      background: rgba(26, 32, 44, 0.78); color: rgba(226, 232, 240, 0.75);
      border: 1px solid rgba(74, 85, 104, 0.4); font-size: 10.5px;
    }}
    .node-text-sprite.bridge {{
      background: rgba(15, 23, 42, 0.75); color: #90CDF4;
      border: 1px solid rgba(69, 123, 157, 0.35); font-size: 10px;
    }}

    /* WebGL Status & Fallback Notification Banner - Centered, elevated z-index */
    #fallback-alert {{
      display: none; position: absolute; top: 14px; left: 50%; transform: translateX(-50%);
      width: auto; max-width: 580px; padding: 9px 18px; color: #FBD38D;
      background: rgba(45, 55, 72, 0.94); backdrop-filter: blur(10px); -webkit-backdrop-filter: blur(10px);
      border: 1px solid #ED8936; border-radius: 8px; font-size: 12px; line-height: 1.4;
      text-align: center; box-shadow: 0 8px 24px rgba(0, 0, 0, 0.55); z-index: 35;
      pointer-events: auto;
    }}
    #fallback-alert b {{ color: #F6AD55; }}
  </style>
  {"<script>" + inline_js + "</script>" if inline_js else '<script src="https://unpkg.com/3d-force-graph@1.73.4/dist/3d-force-graph.min.js"></script>'}
</head>
<body>
  <!-- Neural Forward-Pass HUD -->
  <div id="hud-panel">
    <div class="progress-track"><div id="progress-fill"></div></div>
    <div id="stage-badge">STAGE 1 / 4</div>
    <div id="stage-title">Semantic Context & Disease Manifold</div>
    <div id="stage-desc">Initializing neural forward pass...</div>
    <div id="score-card">
      <div style="font-weight: 700; color: #00F5D4; font-size: 13px; margin-bottom: 4px;" id="card-cand-name"></div>
      <div style="color: #E2E8F0; margin-bottom: 3px;" id="card-cand-score"></div>
      <div style="color: #A0AEC0; font-size: 11px;" id="card-cand-safety"></div>
    </div>
  </div>

  <!-- Replay & Playback Controls Bar -->
  <div id="controls-panel">
    <button class="hud-btn primary" onclick="replayPrediction()">🔄 Replay Prediction</button>
    <button class="hud-btn" id="play-btn" onclick="togglePlay()">⏸️ Pause</button>
  </div>

  <!-- Interactive Stage Jumping Pills -->
  <div id="pills-row">
    <button class="stage-pill active" onclick="jumpToStage(1)">1. Semantic Context</button>
    <button class="stage-pill" onclick="jumpToStage(2)">2. Graph Propagation</button>
    <button class="stage-pill" onclick="jumpToStage(3)">3. Sparsity & Hub Gate</button>
    <button class="stage-pill" onclick="jumpToStage(4)">4. Final Score</button>
  </div>

  <!-- Navigation Legend -->
  <div id="legend-box">
    <span style="color:#E63946;">● Disease</span> &nbsp;
    <span style="color:#00F5D4;" id="leg-focused">● Focused Candidate</span> &nbsp;
    <span style="color:#2A9D8F;">● Other Drugs</span> &nbsp;
    <span style="color:#457B9D;">▲ Bridge Targets</span><br>
    <span style="color:#CBD5E0; font-weight:600;">Click any candidate node</span> to focus | Rotate: Drag | Zoom: Scroll
  </div>

  <div id="labels-container"></div>

  <!-- Non-Overlapping Elevated Status Banner -->
  <div id="fallback-alert">
    ℹ️ <b>Software Render Mode:</b> Hardware WebGL was not detected. Smooth 2D Canvas Neural Visualizer active with full 4-stage replay & controls.
  </div>

  <div id="3d-graph"></div>
  <canvas id="fallback-canvas"></canvas>

  <script>
    // -------------------------------------------------------------
    // Comprehensive WebGL Capability Detection
    // -------------------------------------------------------------
    function isWebGLSupported() {{
      try {{
        const testCanvas = document.createElement('canvas');
        const gl = testCanvas.getContext('webgl2') ||
                   testCanvas.getContext('webgl') ||
                   testCanvas.getContext('experimental-webgl');
        return Boolean(gl && gl instanceof WebGLRenderingContext || (window.WebGL2RenderingContext && gl instanceof WebGL2RenderingContext));
      }} catch (e) {{
        return false;
      }}
    }}

    const payload = {graph_json};
    const gNodes = payload.nodes;
    const gLinks = payload.links;
    let focusedRank = payload.focusedRank;

    let currentStage = 1;
    let autoPlay = true;
    let timer = null;
    const STAGE_DURATION = 2800; // 2.8 seconds per stage
    let isFallbackMode = false;

    // Focused path bookkeeping
    let focusedDrugNode = gNodes.find(n => n.type === 'drug' && n.rank === focusedRank);
    let focusedDrugId = focusedDrugNode ? focusedDrugNode.id : null;
    let focusedBridgeIds = new Set();

    function refreshFocusedPath(newRank) {{
      focusedRank = newRank;
      focusedDrugNode = gNodes.find(n => n.type === 'drug' && n.rank === focusedRank);
      focusedDrugId = focusedDrugNode ? focusedDrugNode.id : null;
      focusedBridgeIds.clear();
      gLinks.forEach(l => {{
        if (l.rank === focusedRank && l.type === 'physical') {{
          const targetId = typeof l.target === 'object' ? l.target.id : l.target;
          const sourceId = typeof l.source === 'object' ? l.source.id : l.source;
          if (targetId && targetId !== focusedDrugId && targetId !== 'target_disease') focusedBridgeIds.add(targetId);
          if (sourceId && sourceId !== focusedDrugId && sourceId !== 'target_disease') focusedBridgeIds.add(sourceId);
        }}
      }});
      const legElem = document.getElementById('leg-focused');
      if (legElem) legElem.textContent = `● Candidate #${{focusedRank}}`;
    }}

    refreshFocusedPath(focusedRank);

    function isNodeOnFocusedPath(nodeId) {{
      return (nodeId === 'target_disease' || nodeId === focusedDrugId || focusedBridgeIds.has(nodeId));
    }}

    // UI Elements
    const stageBadge = document.getElementById('stage-badge');
    const stageTitle = document.getElementById('stage-title');
    const stageDesc = document.getElementById('stage-desc');
    const progressFill = document.getElementById('progress-fill');
    const scoreCard = document.getElementById('score-card');
    const playBtn = document.getElementById('play-btn');

    // -------------------------------------------------------------
    // Shared Stage Progression & HUD Updater (Used by 3D and 2D)
    // -------------------------------------------------------------
    function updateStageVisuals(stage) {{
      currentStage = stage;
      progressFill.style.width = (stage * 25) + '%';

      // Update stage quick-jump pills
      document.querySelectorAll('.stage-pill').forEach((pill, idx) => {{
        if (idx + 1 === stage) pill.classList.add('active');
        else pill.classList.remove('active');
      }});

      const candMeta = (payload.candidatesMeta && payload.candidatesMeta[focusedRank]) || {{
        name: payload.candidateName,
        score: payload.candidateScore,
        margin_text: payload.marginText,
        safety_badge: payload.safetyBadge
      }};

      if (stage === 1) {{
        stageBadge.textContent = 'STAGE 1 / 4';
        stageBadge.style.color = '#FF6B6B';
        stageTitle.textContent = 'Semantic & Disease Context (all-MiniLM-L6-v2)';
        stageDesc.innerHTML = `Loaded target <b>${{payload.diseaseName}}</b> (Tier: <span style="color:#F6AD55">${{payload.diseaseTier}}</span>, ${{payload.diseaseDegree}} graph edges). Frozen MiniLM text embedding (384d) projected into latent disease manifold with degree sparsity priors.`;
        scoreCard.style.display = 'none';
      }} else if (stage === 2) {{
        stageBadge.textContent = 'STAGE 2 / 4';
        stageBadge.style.color = '#00E5FF';
        stageTitle.textContent = 'Graph & Bridge Message Passing (GatedRGCN)';
        if (payload.hasPhysicalBridges) {{
          stageDesc.innerHTML = `Propagating 2-hop relational messages through intermediate biological targets and pathways. Relational self-information gates scale topological influence.`;
        }} else {{
          stageDesc.innerHTML = `Data-sparse topological context detected (${{payload.diseaseDegree}} graph edges). Message passing activates multimodal text-embedding bridge links to candidate drugs.`;
        }}
        scoreCard.style.display = 'none';
      }} else if (stage === 3) {{
        stageBadge.textContent = 'STAGE 3 / 4';
        stageBadge.style.color = '#FBBF24';
        stageTitle.textContent = 'Sparsity Multimodal Gate & Hub Penalty';
        stageDesc.innerHTML = `Degree-aware multimodal gating dynamically balances topological vs semantic context. Logarithmic hub penalty (α = ${{payload.noveltyAlpha.toFixed(3)}}) penalizes generic hub compounds.`;
        scoreCard.style.display = 'none';
      }} else if (stage === 4) {{
        stageBadge.textContent = 'STAGE 4 / 4 — FINAL PREDICTION';
        stageBadge.style.color = '#00F5D4';
        stageTitle.textContent = `Scored & Ranked: #${{focusedRank}} ${{candMeta.name}}`;
        stageDesc.innerHTML = `Neural decoder computed asymmetric dot product between compound and disease latent representations. Winning prediction pathway illuminated below. Click any other drug node to inspect its prediction.`;

        document.getElementById('card-cand-name').textContent = `Rank #${{focusedRank}} — ${{candMeta.name}}`;
        document.getElementById('card-cand-score').innerHTML = `Relative Score: <b>${{candMeta.score.toFixed(4)}}</b> | ${{candMeta.margin_text}}`;
        document.getElementById('card-cand-safety').textContent = `DRKG Graph Check: ${{candMeta.safety_badge}}`;
        scoreCard.style.display = 'block';
      }}

      // If running 3D WebGL mode, update 3D shader attributes
      if (!isFallbackMode && window.GraphInstance) {{
        const Graph = window.GraphInstance;
        Graph.nodeColor(node => {{
          if (stage === 1) {{
            if (node.type === 'disease') return '#FF334B';
            return 'rgba(74, 85, 104, 0.4)';
          }} else if (stage === 2) {{
            if (node.type === 'disease') return '#FF6B6B';
            if (node.type === 'bridge') return '#00E5FF';
            if (node.type === 'drug' && node.rank === focusedRank) return '#2EC4B6';
            return 'rgba(74, 85, 104, 0.35)';
          }} else if (stage === 3) {{
            if (node.type === 'disease') return '#E63946';
            if (node.type === 'drug' && node.rank === focusedRank) return '#FBBF24';
            if (node.type === 'bridge') return '#457B9D';
            return 'rgba(74, 85, 104, 0.35)';
          }} else {{ // Stage 4
            if (node.type === 'disease') return '#FF334B';
            if (node.type === 'drug' && node.rank === focusedRank) return '#00F5D4';
            if (node.type === 'bridge' && isNodeOnFocusedPath(node.id)) return '#00E5FF';
            if (node.type === 'bridge') return 'rgba(69, 123, 157, 0.25)';
            return 'rgba(42, 157, 143, 0.3)';
          }}
        }});

        Graph.nodeVal(node => {{
          if (stage === 1 && node.type === 'disease') return 38;
          if (stage === 2 && node.type === 'bridge') return 18;
          if (stage === 3 && node.type === 'drug' && node.rank === focusedRank) return 32;
          if (stage === 4) {{
            if (node.type === 'drug' && node.rank === focusedRank) return 34;
            if (node.type === 'disease') return 30;
            if (isNodeOnFocusedPath(node.id)) return 16;
            return node.val * 0.75;
          }}
          return node.val;
        }});

        Graph.linkColor(link => {{
          const isFocusedLink = (link.rank === focusedRank);
          if (stage === 1) {{
            return isFocusedLink ? 'rgba(255, 107, 107, 0.75)' : 'rgba(100, 116, 139, 0.15)';
          }} else if (stage === 2) {{
            if (link.type === 'physical') return isFocusedLink ? '#00E5FF' : 'rgba(69, 123, 157, 0.35)';
            return isFocusedLink ? '#D8B4FE' : 'rgba(100, 116, 139, 0.15)';
          }} else if (stage === 3) {{
            return isFocusedLink ? '#FBBF24' : 'rgba(100, 116, 139, 0.15)';
          }} else {{ // Stage 4
            if (isFocusedLink) {{
              return (link.type === 'physical') ? '#00F5D4' : '#E879F9';
            }}
            return 'rgba(100, 116, 139, 0.15)';
          }}
        }});

        Graph.linkWidth(link => {{
          const isFocusedLink = (link.rank === focusedRank);
          if (stage === 4 && isFocusedLink) return 4.5;
          if (isFocusedLink) return 3.0;
          return (stage === 4) ? 0.9 : 1.4;
        }});

        Graph.linkDirectionalParticles(link => {{
          const isFocusedLink = (link.rank === focusedRank);
          if (stage === 1) return isFocusedLink ? 3 : 1;
          if (stage === 2) return (link.type === 'physical') ? 5 : (isFocusedLink ? 3 : 1);
          if (stage === 3) return isFocusedLink ? 5 : 1;
          if (stage === 4) return isFocusedLink ? 8 : 1;
          return 2;
        }});

        Graph.linkDirectionalParticleSpeed(link => {{
          const isFocusedLink = (link.rank === focusedRank);
          if (stage === 4 && isFocusedLink) return 0.018;
          if (isFocusedLink) return 0.012;
          return 0.005;
        }});

        Graph.linkDirectionalParticleWidth(link => {{
          const isFocusedLink = (link.rank === focusedRank);
          if (stage === 4 && isFocusedLink) return 3.2;
          return isFocusedLink ? 2.5 : 1.2;
        }});
      }}
    }}

    function stepNext() {{
      if (!autoPlay) return;
      if (currentStage < 4) {{
        updateStageVisuals(currentStage + 1);
        timer = setTimeout(stepNext, STAGE_DURATION);
      }} else {{
        autoPlay = false;
        playBtn.innerHTML = '▶️ Play';
      }}
    }}

    window.replayPrediction = function() {{
      clearTimeout(timer);
      autoPlay = true;
      playBtn.innerHTML = '⏸️ Pause';
      updateStageVisuals(1);
      timer = setTimeout(stepNext, STAGE_DURATION);
    }};

    window.togglePlay = function() {{
      if (autoPlay) {{
        autoPlay = false;
        clearTimeout(timer);
        playBtn.innerHTML = '▶️ Play';
      }} else {{
        autoPlay = true;
        playBtn.innerHTML = '⏸️ Pause';
        if (currentStage >= 4) {{
          updateStageVisuals(1);
        }}
        timer = setTimeout(stepNext, STAGE_DURATION);
      }}
    }};

    window.jumpToStage = function(s) {{
      clearTimeout(timer);
      autoPlay = false;
      playBtn.innerHTML = '▶️ Play';
      updateStageVisuals(s);
    }};

    // -------------------------------------------------------------
    // Animated 2D HTML5 Canvas Fallback Visualizer
    // -------------------------------------------------------------
    function initCanvas2DFallback() {{
      isFallbackMode = true;
      document.getElementById('3d-graph').style.display = 'none';
      document.getElementById('labels-container').style.display = 'none';
      const canvas = document.getElementById('fallback-canvas');
      canvas.style.display = 'block';
      const ctx = canvas.getContext('2d');

      const alertBanner = document.getElementById('fallback-alert');
      alertBanner.style.display = 'block';

      function resize() {{
        canvas.width = canvas.parentElement ? canvas.parentElement.clientWidth : window.innerWidth;
        canvas.height = 650;
      }}
      resize();
      window.addEventListener('resize', resize);

      // Node spatial layout positions (centered disease with orbital candidates & bridges)
      const centerX = () => canvas.width / 2;
      const centerY = () => canvas.height / 2 + 10;
      let animTime = 0;

      // Assign deterministic angles to candidates
      const drugNodes = gNodes.filter(n => n.type === 'drug');
      const bridgeNodes = gNodes.filter(n => n.type === 'bridge');
      const diseaseNode = gNodes.find(n => n.type === 'disease');

      // Click to focus detection on 2D canvas
      canvas.addEventListener('click', (evt) => {{
        const rect = canvas.getBoundingClientRect();
        const mouseX = evt.clientX - rect.left;
        const mouseY = evt.clientY - rect.top;

        // Check if any drug node was clicked
        drugNodes.forEach(dn => {{
          if (typeof dn.cx === 'number' && typeof dn.cy === 'number') {{
            const dist = Math.hypot(mouseX - dn.cx, mouseY - dn.cy);
            if (dist <= 26) {{
              refreshFocusedPath(dn.rank);
              window.replayPrediction();
            }}
          }}
        }});
      }});

      function drawFallbackFrame() {{
        animTime += 0.02;
        ctx.clearRect(0, 0, canvas.width, canvas.height);

        const cx = centerX();
        const cy = centerY();

        // 1. Draw central glowing target disease orbital rings
        ctx.save();
        ctx.beginPath();
        ctx.arc(cx, cy, 65 + Math.sin(animTime * 1.5) * 3, 0, Math.PI * 2);
        ctx.strokeStyle = 'rgba(230, 57, 70, 0.35)';
        ctx.setLineDash([4, 6]);
        ctx.lineWidth = 1.5;
        ctx.stroke();

        ctx.beginPath();
        ctx.arc(cx, cy, 95 + Math.cos(animTime * 1.2) * 4, 0, Math.PI * 2);
        ctx.strokeStyle = 'rgba(0, 245, 212, 0.22)';
        ctx.setLineDash([2, 8]);
        ctx.lineWidth = 1;
        ctx.stroke();
        ctx.restore();

        // Compute 2D positions for intermediate bridges & drug candidates
        const drugRadius = Math.min(canvas.width, canvas.height) * 0.36;
        const bridgeRadius = drugRadius * 0.52;

        drugNodes.forEach((dn, idx) => {{
          const angle = (idx / drugNodes.length) * Math.PI * 2 - Math.PI / 2;
          dn.cx = cx + Math.cos(angle) * drugRadius;
          dn.cy = cy + Math.sin(angle) * (drugRadius * 0.78);
        }});

        bridgeNodes.forEach((bn, idx) => {{
          const angle = ((idx + 0.5) / Math.max(1, bridgeNodes.length)) * Math.PI * 2 - Math.PI / 2;
          bn.cx = cx + Math.cos(angle) * bridgeRadius;
          bn.cy = cy + Math.sin(angle) * (bridgeRadius * 0.78);
        }});

        if (diseaseNode) {{
          diseaseNode.cx = cx;
          diseaseNode.cy = cy;
        }}

        // 2. Draw connections (links) with animated particle flow
        gLinks.forEach(l => {{
          const srcNode = gNodes.find(n => n.id === (typeof l.source === 'object' ? l.source.id : l.source));
          const tgtNode = gNodes.find(n => n.id === (typeof l.target === 'object' ? l.target.id : l.target));
          if (!srcNode || !tgtNode || typeof srcNode.cx !== 'number' || typeof tgtNode.cx !== 'number') return;

          const isFocusedLink = (l.rank === focusedRank);

          ctx.save();
          ctx.beginPath();
          ctx.moveTo(srcNode.cx, srcNode.cy);
          ctx.lineTo(tgtNode.cx, tgtNode.cy);

          if (isFocusedLink) {{
            if (currentStage === 4) {{
              ctx.strokeStyle = (l.type === 'physical') ? '#00F5D4' : '#E879F9';
              ctx.lineWidth = 4;
              ctx.shadowColor = '#00F5D4';
              ctx.shadowBlur = 12;
            }} else if (currentStage === 3) {{
              ctx.strokeStyle = '#FBBF24';
              ctx.lineWidth = 3;
            }} else if (currentStage === 2) {{
              ctx.strokeStyle = (l.type === 'physical') ? '#00E5FF' : '#D8B4FE';
              ctx.lineWidth = 2.8;
            }} else {{
              ctx.strokeStyle = 'rgba(255, 107, 107, 0.75)';
              ctx.lineWidth = 2.5;
            }}
          }} else {{
            // Faint non-focused edges keep neighborhood legible
            ctx.strokeStyle = 'rgba(100, 116, 139, 0.15)';
            ctx.lineWidth = 1.2;
            if (l.type === 'semantic') ctx.setLineDash([4, 4]);
          }}
          ctx.stroke();
          ctx.restore();

          // Directional flow pulse particle
          if (isFocusedLink || currentStage >= 3) {{
            const pSpeed = isFocusedLink ? (currentStage === 4 ? 0.015 : 0.009) : 0.004;
            const progress = (animTime * pSpeed * 60 + (l.rank * 0.2)) % 1;
            const px = srcNode.cx + (tgtNode.cx - srcNode.cx) * progress;
            const py = srcNode.cy + (tgtNode.cy - srcNode.cy) * progress;

            ctx.save();
            ctx.beginPath();
            ctx.arc(px, py, isFocusedLink ? 3.5 : 2, 0, Math.PI * 2);
            ctx.fillStyle = isFocusedLink ? (currentStage === 4 ? '#00F5D4' : '#FBBF24') : 'rgba(160, 174, 192, 0.4)';
            ctx.fill();
            ctx.restore();
          }}
        }});

        // 3. Draw Bridge Target Nodes
        bridgeNodes.forEach(bn => {{
          const isOnPath = isNodeOnFocusedPath(bn.id);
          ctx.save();
          ctx.beginPath();
          ctx.arc(bn.cx, bn.cy, 9, 0, Math.PI * 2);
          ctx.fillStyle = isOnPath && currentStage >= 2 ? '#00E5FF' : '#457B9D';
          if (isOnPath && currentStage === 2) {{
            ctx.shadowColor = '#00E5FF';
            ctx.shadowBlur = 10;
          }}
          ctx.fill();
          ctx.strokeStyle = '#A8DADC';
          ctx.lineWidth = 1.5;
          ctx.stroke();

          // Label
          ctx.font = '10px -apple-system, BlinkMacSystemFont, sans-serif';
          ctx.fillStyle = '#90CDF4';
          ctx.textAlign = 'center';
          ctx.fillText(bn.name.slice(0, 14), bn.cx, bn.cy + 20);
          ctx.restore();
        }});

        // 4. Draw Candidate Drug Nodes
        drugNodes.forEach(dn => {{
          const isFocused = (dn.rank === focusedRank);
          const radius = isFocused ? (currentStage === 4 ? 22 : 18) : 14;

          ctx.save();
          ctx.beginPath();
          ctx.arc(dn.cx, dn.cy, radius, 0, Math.PI * 2);

          if (isFocused) {{
            if (currentStage === 4) ctx.fillStyle = '#00F5D4';
            else if (currentStage === 3) ctx.fillStyle = '#FBBF24';
            else if (currentStage === 2) ctx.fillStyle = '#2EC4B6';
            else ctx.fillStyle = 'rgba(74, 85, 104, 0.7)';
            ctx.shadowColor = ctx.fillStyle;
            ctx.shadowBlur = 14;
          }} else {{
            ctx.fillStyle = (currentStage === 4) ? 'rgba(42, 157, 143, 0.35)' : '#2A9D8F';
          }}
          ctx.fill();
          ctx.strokeStyle = isFocused ? '#FFFFFF' : 'rgba(255, 255, 255, 0.2)';
          ctx.lineWidth = isFocused ? 2.5 : 1.2;
          ctx.stroke();

          // Drug Label Pill
          ctx.font = isFocused ? 'bold 11px -apple-system, BlinkMacSystemFont, sans-serif' : '10.5px -apple-system, BlinkMacSystemFont, sans-serif';
          ctx.fillStyle = isFocused ? '#FFFFFF' : 'rgba(226, 232, 240, 0.75)';
          ctx.textAlign = 'center';
          const shortName = dn.name.length > 18 ? dn.name.slice(0, 16) + '..' : dn.name;
          ctx.fillText(`#${{dn.rank}} ${{shortName}}`, dn.cx, dn.cy + radius + 15);
          ctx.restore();
        }});

        // 5. Draw Central Target Disease Node
        if (diseaseNode) {{
          ctx.save();
          const dRadius = (currentStage === 1) ? 26 + Math.sin(animTime * 3) * 2 : 22;
          ctx.beginPath();
          ctx.arc(cx, cy, dRadius, 0, Math.PI * 2);
          ctx.fillStyle = (currentStage === 1) ? '#FF334B' : '#E63946';
          ctx.shadowColor = '#FF334B';
          ctx.shadowBlur = (currentStage === 1) ? 18 : 8;
          ctx.fill();
          ctx.strokeStyle = '#FFFFFF';
          ctx.lineWidth = 2.5;
          ctx.stroke();

          // Disease Name Label
          ctx.font = 'bold 12px -apple-system, BlinkMacSystemFont, sans-serif';
          ctx.fillStyle = '#FFFFFF';
          ctx.textAlign = 'center';
          const dLabel = diseaseNode.name.length > 24 ? diseaseNode.name.slice(0, 22) + '...' : diseaseNode.name;
          ctx.fillText(dLabel, cx, cy - dRadius - 10);
          ctx.restore();
        }}

        requestAnimationFrame(drawFallbackFrame);
      }}

      requestAnimationFrame(drawFallbackFrame);
      updateStageVisuals(1);
      timer = setTimeout(stepNext, STAGE_DURATION);
    }}

    // -------------------------------------------------------------
    // Main Initialization Flow with Try/Catch WebGL Guard
    // -------------------------------------------------------------
    const webglAvailable = isWebGLSupported();

    if (!webglAvailable || typeof ForceGraph3D !== 'function') {{
      console.warn("Hardware WebGL not detected or ForceGraph3D unavailable. Launching 2D Canvas Neural Visualizer.");
      initCanvas2DFallback();
    }} else {{
      try {{
        // Initialize 3D Force Graph
        const elem = document.getElementById('3d-graph');
        const Graph = ForceGraph3D()(elem)
          .graphData({{ nodes: gNodes, links: gLinks }})
          .backgroundColor('#0E1117')
          .nodeLabel(node => `<div style="background:#1A202C;padding:8px 12px;border-radius:6px;border:1px solid #4A5568;color:#FFF;font-size:12px;box-shadow:0 4px 12px rgba(0,0,0,0.5);"><b>${{node.name}}</b> (${{node.type}})<br><span style="color:#A0AEC0;">${{node.type === 'drug' ? 'Rank #' + node.rank + ' (Click to Focus)' : (node.type === 'disease' ? 'Target Disease' : 'Intermediate Target')}}</span></div>`)
          .nodeRelSize(3)
          .nodeResolution(16)
          .linkLabel('name');

        window.GraphInstance = Graph;

        Graph.d3Force('charge').strength(-220);
        Graph.d3Force('link').distance(link => link.type === 'semantic' ? 220 : 130);

        // Orbital Halo Ring around Target Disease Node
        try {{
          if (window.THREE && window.THREE.BufferGeometry && window.THREE.Line && window.THREE.LineBasicMaterial) {{
            const ringRadius = 42;
            const segments = 64;
            const positions = [];
            for (let i = 0; i <= segments; i++) {{
              const theta = (i / segments) * Math.PI * 2;
              positions.push(Math.cos(theta) * ringRadius, Math.sin(theta) * ringRadius, 0);
            }}
            const ringGeom = new window.THREE.BufferGeometry();
            ringGeom.setAttribute('position', new window.THREE.BufferAttribute(new Float32Array(positions), 3));
            const ringMat = new window.THREE.LineBasicMaterial({{
              color: 0xFF6B6B,
              transparent: true,
              opacity: 0.35,
              linewidth: 1
            }});
            const ringObj = new window.THREE.Line(ringGeom, ringMat);
            ringObj.name = "disease_orbital_ring";
            Graph.scene().add(ringObj);

            // Second subtle cross ring for 3D sphere feel
            const ringGeom2 = new window.THREE.BufferGeometry();
            const positions2 = [];
            for (let i = 0; i <= segments; i++) {{
              const theta = (i / segments) * Math.PI * 2;
              positions2.push(Math.cos(theta) * (ringRadius * 0.85), 0, Math.sin(theta) * (ringRadius * 0.85));
            }}
            ringGeom2.setAttribute('position', new window.THREE.BufferAttribute(new Float32Array(positions2), 3));
            const ringMat2 = new window.THREE.LineBasicMaterial({{
              color: 0x00F5D4,
              transparent: true,
              opacity: 0.22,
              linewidth: 1
            }});
            const ringObj2 = new window.THREE.Line(ringGeom2, ringMat2);
            ringObj2.name = "disease_orbital_ring2";
            Graph.scene().add(ringObj2);

            // Keep rings centered on disease node during layout ticks
            Graph.onEngineTick(() => {{
              const dNode = gNodes.find(n => n.type === 'disease');
              if (dNode && typeof dNode.x === 'number') {{
                ringObj.position.set(dNode.x, dNode.y, dNode.z);
                ringObj2.position.set(dNode.x, dNode.y, dNode.z);
              }}
            }});
          }}
        }} catch (ringErr) {{
          console.warn("Orbital ring initialization skipped:", ringErr);
        }}

        // Always-Visible 2D Text Sprite Labels Overlay
        const labelsContainer = document.getElementById('labels-container');
        const labelElements = [];

        gNodes.forEach(node => {{
          const el = document.createElement('div');
          el.className = 'node-text-sprite';
          if (node.type === 'disease') {{
            el.classList.add('disease');
            el.textContent = node.name.length > 24 ? node.name.slice(0, 22) + '...' : node.name;
          }} else if (node.type === 'drug') {{
            el.dataset.rank = node.rank;
            el.classList.add(node.rank === focusedRank ? 'focused' : 'other-drug');
            const shortName = node.name.length > 20 ? node.name.slice(0, 18) + '...' : node.name;
            el.textContent = `#${{node.rank}} ${{shortName}}`;
          }} else {{
            el.classList.add('bridge');
            el.textContent = node.name.length > 16 ? node.name.slice(0, 14) + '..' : node.name;
          }}
          labelsContainer.appendChild(el);
          labelElements.push({{ node, el }});
        }});

        function updateSpriteLabels() {{
          labelElements.forEach(({{ node, el }}) => {{
            if (typeof node.x !== 'number') return;
            try {{
              const coords = Graph.graph2ScreenCoords(node.x, node.y, node.z);
              if (coords && coords.x >= -60 && coords.x <= window.innerWidth + 60 && coords.y >= -60 && coords.y <= window.innerHeight + 60) {{
                el.style.display = 'block';
                el.style.left = coords.x + 'px';
                el.style.top = (coords.y - 14) + 'px';
              }} else {{
                el.style.display = 'none';
              }}
            }} catch (e) {{
              el.style.display = 'none';
            }}

            // Dynamically refresh class when focusedRank switches
            if (node.type === 'drug') {{
              if (node.rank === focusedRank) {{
                el.className = 'node-text-sprite focused';
                el.style.opacity = '1';
                el.style.transform = 'translate(-50%, -100%) scale(1.08)';
              }} else {{
                el.className = 'node-text-sprite other-drug';
                el.style.opacity = (currentStage === 4) ? '0.5' : '0.75';
                el.style.transform = 'translate(-50%, -100%) scale(1.0)';
              }}
            }}
          }});
        }}

        function renderLoop() {{
          updateSpriteLabels();
          requestAnimationFrame(renderLoop);
        }}
        requestAnimationFrame(renderLoop);

        // Click-to-Focus & Smooth Camera Orbit
        Graph.onNodeClick(node => {{
          if (!node) return;
          if (node.type === 'drug' && node.rank) {{
            refreshFocusedPath(node.rank);

            const distance = 160;
            const distRatio = 1 + distance / Math.hypot(node.x || 1, node.y || 1, node.z || 1);
            Graph.cameraPosition(
              {{ x: (node.x || 0) * distRatio, y: (node.y || 0) * distRatio, z: (node.z || 0) * distRatio + 40 }},
              {{ x: node.x || 0, y: node.y || 0, z: node.z || 0 }},
              1200
            );

            window.replayPrediction();
          }} else if (node.type === 'disease') {{
            Graph.cameraPosition({{ x: 0, y: 0, z: 280 }}, {{ x: node.x || 0, y: node.y || 0, z: node.z || 0 }}, 1000);
          }}
        }});

        // Auto-start forward-pass animation in 3D mode
        updateStageVisuals(1);
        timer = setTimeout(stepNext, STAGE_DURATION);

      }} catch (webglInitErr) {{
        console.error("ForceGraph3D initialization failed, engaging Canvas 2D fallback:", webglInitErr);
        initCanvas2DFallback();
      }}
    }}
  </script>
</body>
</html>
"""
    try:
        components.html(html_3d, height=660, scrolling=False)
    except Exception as e:
        st.error(f"3D WebGL rendering notice: {e}")
'''

# Find the render_3d_force_graph block
pattern = r"def render_3d_force_graph\(graph_data: dict, focused_rank: int = 1, novelty_alpha: float = 0\.005\):.*?(?=#  -----------------------------------------------------------\n#  8\. Main Streamlit Application)"
match = re.search(pattern, content, re.DOTALL)
if match:
    new_content = content[:match.start()] + new_render_func + "\n\n\n" + content[match.end():]
    with open("18_master_dashboard.py", "w", encoding="utf-8") as f:
        f.write(new_content)
    print("Successfully upgraded render_3d_force_graph in 18_master_dashboard.py!")
else:
    print("Could not match render_3d_force_graph in 18_master_dashboard.py!")
