import tkinter as tk
from tkinter import messagebox, Toplevel, ttk, filedialog
import numpy as np
import matplotlib
import matplotlib.colors as mcolors
import matplotlib.cm as mcm
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
from matplotlib.font_manager import fontManager
import json
import math

from lptn_core import (MM3_TO_M3, Material, calc_resistance_mm, calc_resistance_parts,
                       floating_nodes, solve_steady, solve_transient, step_count)

CMAP_NAME = "coolwarm"   # 青(冷)→赤(熱)

# グラフで日本語のノード名が文字化けしないよう、使えるフォントを優先順に指定する
_installed = {f.name for f in fontManager.ttflist}
matplotlib.rcParams["font.family"] = ["DejaVu Sans"] + [
    f for f in ("Yu Gothic", "Meiryo", "Hiragino Sans", "Noto Sans CJK JP") if f in _installed
]

# --- データモデル ---
class ThermalNode:
    def __init__(self, canvas_id, name="Node"):
        self.canvas_id    = canvas_id
        self.name         = name
        self.power        = 0.0
        self.fixed_temp   = None
        self.material_name = "Aluminum"
        self.volume       = 100000.0
        self.initial_temp = 25.0
        self.text_id      = None
        self.temp_text_id = None   # 温度表示用テキストID

class ThermalLink:
    def __init__(self, line_id, node_a, node_b):
        self.line_id   = line_id
        self.label_id  = None   # 熱抵抗・熱流量の表示用テキストID
        self.arrow_id  = None   # 熱流の向きを示す矢印ID
        self.plate_id  = None   # ラベルを読みやすくする白い下地のID
        self.node_a    = node_a
        self.node_b    = node_b
        self.resistance = 1.0
        self.calc_mode  = "Direct"
        self.use_axis   = "Default"
        self.area  = 100.0
        self.l1    = 5.0
        self.l2    = 5.0
        self.contact_resistance = 0.0  # [m²K/W]


# --- カラーマップユーティリティ ---
def temp_to_hex(temp, t_min, t_max):
    cmap = matplotlib.colormaps[CMAP_NAME]
    norm_val = 0.5 if t_max == t_min else np.clip((temp - t_min) / (t_max - t_min), 0.0, 1.0)
    r, g, b, _ = cmap(norm_val)
    return "#{:02x}{:02x}{:02x}".format(int(r*255), int(g*255), int(b*255))

def contrast_color(hex_color):
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2],16), int(h[2:4],16), int(h[4:6],16)
    return "black" if (0.299*r + 0.587*g + 0.114*b) > 128 else "white"


# --- リンク設定専用ウィンドウ ---
class LinkSettingsWindow(Toplevel):
    def __init__(self, parent, link, materials, nodes):
        super().__init__(parent)
        self.title("リンク設定")
        self.link = link; self.materials = materials; self.nodes = nodes
        self.result = None
        self.grab_set()

        tk.Label(self, text="Mode:").grid(row=0, column=0, padx=10, pady=5)
        self.combo_mode = ttk.Combobox(self, values=["Direct","Shape"], state="readonly")
        self.combo_mode.set(link.calc_mode)
        self.combo_mode.grid(row=0, column=1, padx=10, pady=5)
        self.combo_mode.bind("<<ComboboxSelected>>", self.refresh_ui)

        self.input_frame = tk.Frame(self)
        self.input_frame.grid(row=1, column=0, columnspan=2, padx=10, pady=5)

        self.lbl_res_val = tk.Label(self, text="抵抗: --- K/W", fg="blue", font=("Arial",9,"bold"))
        self.lbl_res_val.grid(row=2, column=0, columnspan=2, pady=5)
        self.lbl_breakdown = tk.Label(self, text="", fg="#555555", font=("Arial",8))
        self.lbl_breakdown.grid(row=3, column=0, columnspan=2, pady=2)

        self.entries = {}
        self.refresh_ui()
        tk.Button(self, text="OK", command=self.on_ok, width=15).grid(row=4, columnspan=2, pady=10)

    def clear_frame(self):
        for w in self.input_frame.winfo_children(): w.destroy()
        self.entries = {}

    def refresh_ui(self, event=None):
        self.clear_frame()
        mode = self.combo_mode.get()
        if mode == "Direct":
            self.add_entry("抵抗 [K/W]", self.link.resistance)
            self.lbl_res_val.grid_remove(); self.lbl_breakdown.grid_remove()
        elif mode == "Shape":
            self.add_entry("面積 A [mm²]", self.link.area)
            self.add_entry("長さ L1 [mm]", self.link.l1)
            self.add_entry("長さ L2 [mm]", self.link.l2)
            row = len(self.entries)
            tk.Frame(self.input_frame, height=1, bg="#cccccc").grid(row=row, column=0, columnspan=2, sticky="ew", pady=(8,2))
            tk.Label(self.input_frame, text="── 接触熱抵抗 ──", fg="#666666", font=("Arial",8)).grid(row=row+1, column=0, columnspan=2, pady=(0,4))
            tk.Label(self.input_frame, text="接触熱抵抗 Rc [m²K/W]:").grid(row=row+2, column=0, sticky="e", pady=2)
            self.entry_contact = tk.Entry(self.input_frame, width=12)
            self.entry_contact.insert(0, str(self.link.contact_resistance))
            self.entry_contact.grid(row=row+2, column=1, pady=2)
            self.entry_contact.bind("<KeyRelease>", lambda ev: self.update_calc_res())
            tk.Label(self.input_frame, text="(0 = なし)", fg="#888888", font=("Arial",8)).grid(row=row+3, column=1, sticky="w")
            tk.Label(self.input_frame, text="使用する軸:").grid(row=row+4, column=0, sticky="e", pady=2)
            self.combo_axis = ttk.Combobox(self.input_frame, values=["Default","X","Y","Z"], state="readonly")
            self.combo_axis.set(self.link.use_axis)
            self.combo_axis.grid(row=row+4, column=1, pady=2)
            self.combo_axis.bind("<<ComboboxSelected>>", lambda ev: self.update_calc_res())
            self.lbl_res_val.grid(); self.lbl_breakdown.grid()
            self.update_calc_res()

    def add_entry(self, label, value):
        row = len(self.entries)
        tk.Label(self.input_frame, text=label).grid(row=row, column=0, sticky="e", pady=2)
        e = tk.Entry(self.input_frame); e.insert(0, str(value))
        e.grid(row=row, column=1, pady=2)
        e.bind("<KeyRelease>", lambda ev: self.update_calc_res())
        self.entries[label] = e

    def update_calc_res(self):
        try:
            if self.combo_mode.get() == "Shape":
                a  = float(self.entries["面積 A [mm²]"].get())
                l1 = float(self.entries["長さ L1 [mm]"].get())
                l2 = float(self.entries["長さ L2 [mm]"].get())
                rc = float(self.entry_contact.get())
                axis = self.combo_axis.get()
                m1 = self.materials[self.nodes[self.link.node_a].material_name]
                m2 = self.materials[self.nodes[self.link.node_b].material_name]
                r1, r_c, r2 = calc_resistance_parts(a, l1, l2, m1, m2, axis, rc)
                self.lbl_res_val.config(text=f"合計抵抗: {r1+r_c+r2:.4f} K/W")
                if rc > 0:
                    self.lbl_breakdown.config(text=f"R_mat1={r1:.4f}  +  R_contact={r_c:.4f}  +  R_mat2={r2:.4f}")
                else:
                    self.lbl_breakdown.config(text=f"R_mat1={r1:.4f}  +  R_mat2={r2:.4f}  (接触抵抗なし)")
        except Exception:
            self.lbl_res_val.config(text="計算エラー: 数値を確認")
            self.lbl_breakdown.config(text="")

    def on_ok(self):
        try:
            mode = self.combo_mode.get(); self.link.calc_mode = mode
            if mode == "Direct":
                self.link.resistance = float(self.entries["抵抗 [K/W]"].get())
            elif mode == "Shape":
                self.link.area = float(self.entries["面積 A [mm²]"].get())
                self.link.l1   = float(self.entries["長さ L1 [mm]"].get())
                self.link.l2   = float(self.entries["長さ L2 [mm]"].get())
                self.link.contact_resistance = float(self.entry_contact.get())
                self.link.use_axis = self.combo_axis.get()
                m1 = self.materials[self.nodes[self.link.node_a].material_name]
                m2 = self.materials[self.nodes[self.link.node_b].material_name]
                self.link.resistance = calc_resistance_mm(
                    self.link.area, self.link.l1, self.link.l2, m1, m2,
                    self.link.use_axis, self.link.contact_resistance)
            self.result = True
            self.destroy()
        except Exception as e:
            messagebox.showerror("Error", f"入力値が正しくありません: {e}")


# --- メインエディタ ---
class ThermalEditor:
    def __init__(self, root):
        self.root = root
        self.root.title("Thermal Expert Solver - mm Unit")
        self.materials = {
            "Aluminum": Material("Aluminum", 237,  2700, 900),
            "Copper":   Material("Copper",   401,  8960, 385),
            "Air":      Material("Air",      0.026, 1.2, 1006),
        }
        self.nodes = {}; self.links = []
        self.selected_item = None; self.connection_start = None; self.temp_line = None
        self.last_history = None; self.last_dt = None   # 定常解析の結果では last_dt は None
        self.hidden_nodes = set(); self.time_cursor = None
        self.cmap_t_min = None; self.cmap_t_max = None
        self.setup_ui()

    def setup_ui(self):
        toolbar = tk.Frame(self.root, bg="#eceff1", pady=5)
        toolbar.pack(side=tk.TOP, fill=tk.X)
        tk.Label(toolbar, text="解析時間[s]:", bg="#eceff1").pack(side=tk.LEFT, padx=5)
        self.ent_total_time = tk.Entry(toolbar, width=6); self.ent_total_time.insert(0,"10000"); self.ent_total_time.pack(side=tk.LEFT)
        tk.Label(toolbar, text="dt[s]:", bg="#eceff1").pack(side=tk.LEFT, padx=5)
        self.ent_dt = tk.Entry(toolbar, width=6); self.ent_dt.insert(0,"1.0"); self.ent_dt.pack(side=tk.LEFT)
        tk.Button(toolbar, text="保存",    command=self.save_model).pack(side=tk.LEFT, padx=10)
        tk.Button(toolbar, text="読込",    command=self.load_model).pack(side=tk.LEFT, padx=5)
        tk.Button(toolbar, text="解析実行", command=self.solve, bg="#1976D2", fg="white").pack(side=tk.LEFT, padx=10)
        tk.Button(toolbar, text="定常解析", command=self.solve_steady_state, bg="#00796B", fg="white").pack(side=tk.LEFT, padx=5)
        tk.Button(toolbar, text="CSV出力", command=self.export_csv, bg="#388E3C", fg="white").pack(side=tk.LEFT, padx=5)
        self.colormap_visible = tk.BooleanVar(value=True)
        tk.Checkbutton(toolbar, text="カラーマップ表示", variable=self.colormap_visible,
                       bg="#eceff1", command=self.toggle_colormap).pack(side=tk.LEFT, padx=10)
        self.link_labels_visible = tk.BooleanVar(value=True)
        tk.Checkbutton(toolbar, text="熱抵抗・熱流量表示", variable=self.link_labels_visible,
                       bg="#eceff1", command=self.update_link_labels).pack(side=tk.LEFT, padx=5)

        self.main_pane = tk.PanedWindow(self.root, orient=tk.HORIZONTAL, sashrelief=tk.RAISED, sashwidth=4)
        self.main_pane.pack(fill=tk.BOTH, expand=True)

        # 材料パネル
        self.mat_panel = tk.LabelFrame(self.main_pane, text="材料リスト", padx=5, pady=5)
        self.mat_list  = tk.Listbox(self.mat_panel); self.mat_list.pack(fill=tk.BOTH, expand=True)
        self.mat_list.bind("<Double-Button-1>", self.edit_material_action)
        self.update_mat_list_ui()
        f = tk.Frame(self.mat_panel); f.pack(fill=tk.X, pady=5)
        tk.Button(f, text="追加", command=self.add_material_action).pack(side=tk.LEFT, fill=tk.X, expand=True)
        tk.Button(f, text="削除", command=self.delete_material_action).pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.main_pane.add(self.mat_panel, width=180)

        # キャンバス
        self.canvas_frame = tk.Frame(self.main_pane)
        self.canvas = tk.Canvas(self.canvas_frame, bg="white")
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.canvas.bind("<Button-1>",        self.on_click)
        self.canvas.bind("<B1-Motion>",       self.on_drag)
        self.canvas.bind("<Double-Button-1>", self.on_double_click)
        self.canvas.bind("<Button-3>",        self.start_conn)
        self.canvas.bind("<B3-Motion>",       self.draw_conn)
        self.canvas.bind("<ButtonRelease-3>", self.end_conn)
        self.root.bind("<Delete>",    self.delete_item)
        self.root.bind("<BackSpace>", self.delete_item)
        self.main_pane.add(self.canvas_frame, width=450)

        # 右パネル（グラフ + カラーバー + スライダー）
        self.right_panel = tk.Frame(self.main_pane)

        self.graph_panel = tk.LabelFrame(self.right_panel, text="解析結果")
        # pyplot は隠しウィンドウを作り、閉じてもプロセスが残るため Figure を直接使う
        self.fig = Figure(figsize=(4, 3.5), dpi=100); self.ax = self.fig.add_subplot()
        self.graph_canvas = FigureCanvasTkAgg(self.fig, master=self.graph_panel)
        graph_tools = tk.Frame(self.graph_panel); graph_tools.pack(side=tk.BOTTOM, fill=tk.X)
        self.node_menu_button = tk.Menubutton(graph_tools, text="表示ノード ▾", relief=tk.RAISED)
        self.node_menu = tk.Menu(self.node_menu_button, tearoff=0, postcommand=self.build_node_menu)
        self.node_menu_button.config(menu=self.node_menu)
        self.node_menu_button.pack(side=tk.RIGHT, padx=5)
        self.graph_toolbar = NavigationToolbar2Tk(self.graph_canvas, graph_tools, pack_toolbar=False)
        self.graph_toolbar.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.graph_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        # カラーバー
        self.cbar_panel = tk.LabelFrame(self.right_panel, text="温度スケール [°C]")
        self.cbar_panel.pack(side=tk.BOTTOM, fill=tk.X, padx=5, pady=(0,3))
        self.cbar_fig = Figure(figsize=(4, 0.45), dpi=100); self.cbar_ax = self.cbar_fig.add_subplot()
        self.cbar_fig.subplots_adjust(left=0.05, right=0.95, top=0.85, bottom=0.4)
        self.cbar_canvas = FigureCanvasTkAgg(self.cbar_fig, master=self.cbar_panel)
        self.cbar_canvas.get_tk_widget().pack(fill=tk.X)

        # 時刻スライダー
        self.slider_frame = tk.LabelFrame(self.right_panel, text="時刻スライダー")
        self.slider_frame.pack(side=tk.BOTTOM, fill=tk.X, padx=5, pady=(0,5), before=self.cbar_panel)
        self.time_slider = tk.Scale(self.slider_frame, orient=tk.HORIZONTAL,
                                    from_=0, to=1, resolution=1, command=self.on_slider_change)
        self.time_slider.pack(fill=tk.X, padx=5)
        self.lbl_time = tk.Label(self.slider_frame, text="時刻: --- s", font=("Arial",9))
        self.lbl_time.pack()

        # 高さの決まった部品を先に配置し、残りをグラフに使う (スライダーが画面外に出るのを防ぐ)
        self.graph_panel.pack(fill=tk.BOTH, expand=True)
        self.main_pane.add(self.right_panel, width=450)

    # ── カラーマップ ──────────────────────────────────────────

    def apply_colormap(self, step_index):
        """指定ステップのノード色と温度数値を更新"""
        if not self.last_history or not self.colormap_visible.get(): return
        for nid, node in self.nodes.items():
            temp  = self.last_history[nid][step_index]
            color = temp_to_hex(temp, self.cmap_t_min, self.cmap_t_max)
            fg    = contrast_color(color)
            self.canvas.itemconfig(nid, fill=color, outline="#444444")
            self.canvas.itemconfig(node.text_id, fill=fg)
            cx, cy = self.get_center(nid)
            temp_str = f"{temp:.1f}°C"
            if node.temp_text_id is None:
                node.temp_text_id = self.canvas.create_text(
                    cx, cy+12, text=temp_str, font=("Arial",7,"bold"), fill=fg, tags="temp_label")
            else:
                self.canvas.coords(node.temp_text_id, cx, cy+12)
                self.canvas.itemconfig(node.temp_text_id, text=temp_str, fill=fg)

    def clear_colormap(self):
        """カラーマップをリセットして初期色に戻す"""
        for nid, node in self.nodes.items():
            default = "#ffecb3" if node.fixed_temp is not None else "#e1f5fe"
            self.canvas.itemconfig(nid, fill=default, outline="black")
            self.canvas.itemconfig(node.text_id, fill="black")
            if node.temp_text_id is not None:
                self.canvas.delete(node.temp_text_id)
                node.temp_text_id = None

    def clear_results(self):
        """モデルが変わったら、古い解析結果を破棄して表示を初期状態に戻す"""
        if self.last_history is None: return
        self.last_history = None; self.last_dt = None
        self.clear_colormap(); self.update_link_labels()
        self.draw_graph()
        self.cbar_ax.clear(); self.cbar_canvas.draw()
        self.time_slider.set(0); self.time_slider.config(to=1)
        self.lbl_time.config(text="時刻: --- s")

    def toggle_colormap(self):
        if not self.last_history: return
        if self.colormap_visible.get():
            self.apply_colormap(self.time_slider.get())
        else:
            self.clear_colormap()

    def draw_colorbar(self):
        self.cbar_ax.clear()
        norm = mcolors.Normalize(vmin=self.cmap_t_min, vmax=self.cmap_t_max)
        cb = self.cbar_fig.colorbar(mcm.ScalarMappable(norm=norm, cmap=matplotlib.colormaps[CMAP_NAME]),
                                    cax=self.cbar_ax, orientation="horizontal")
        cb.set_label("Temperature [°C]", fontsize=8)
        cb.ax.tick_params(labelsize=7)
        self.cbar_canvas.draw()

    def on_slider_change(self, val):
        if not self.last_history: return
        self.show_step(int(float(val)))

    def show_step(self, step):
        """指定ステップの時刻・ノード温度・熱流量を表示する"""
        if self.last_dt is None:
            self.lbl_time.config(text="定常状態")
        else:
            self.lbl_time.config(text=f"時刻: {step * self.last_dt:.1f} s")
            if self.time_cursor is not None:
                self.time_cursor.set_xdata([step * self.last_dt] * 2); self.graph_canvas.draw_idle()
        if self.colormap_visible.get():
            self.apply_colormap(step)
        self.update_link_labels(step)

    # ── グラフ ───────────────────────────────────────────────

    def draw_graph(self):
        self.ax.clear(); self.time_cursor = None
        if self.last_history:
            # 色は非表示の有無によらずノードごとに固定する
            shown = [(nid, f"C{i % 10}") for i,nid in enumerate(self.last_history) if nid not in self.hidden_nodes]
            if self.last_dt is None:
                temps = [self.last_history[nid][0] for nid,_ in shown]
                bars = self.ax.barh(range(len(shown)), temps, color=[c for _,c in shown])
                self.ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=8)
                self.ax.set_yticks(range(len(shown)), [self.nodes[nid].name for nid,_ in shown])
                self.ax.invert_yaxis(); self.ax.margins(x=0.15)
                self.ax.set_title("Steady-State Analysis"); self.ax.set_xlabel("Temperature [°C]")
                self.ax.grid(True, axis="x"); self.ax.set_axisbelow(True)
            else:
                for nid,color in shown:
                    h = self.last_history[nid]
                    self.ax.plot(np.arange(len(h))*self.last_dt, h, color=color, label=self.nodes[nid].name)
                self.time_cursor = self.ax.axvline(self.time_slider.get()*self.last_dt, color="#444444", lw=1, ls="--")
                self.ax.set_title("Thermal Transient Analysis (Implicit)")
                self.ax.set_xlabel("Time [s]"); self.ax.set_ylabel("Temperature [°C]")
                if shown: self.ax.legend(fontsize=7)
                self.ax.grid(True)
            self.fig.tight_layout()
        self.graph_toolbar.update()   # 拡大履歴を新しいグラフに合わせてリセット
        self.graph_canvas.draw()

    def build_node_menu(self):
        self.node_menu.delete(0, tk.END)
        self.node_menu.add_command(label="すべて表示", command=lambda: self.set_hidden_nodes(set()))
        self.node_menu.add_command(label="すべて非表示", command=lambda: self.set_hidden_nodes(set(self.nodes)))
        self.node_menu.add_separator()
        self.node_menu_vars = []   # 参照を残さないとチェック状態が消える
        for nid,node in self.nodes.items():
            var = tk.BooleanVar(value=nid not in self.hidden_nodes); self.node_menu_vars.append(var)
            self.node_menu.add_checkbutton(label=node.name, variable=var,
                                           command=lambda nid=nid: self.set_hidden_nodes(self.hidden_nodes ^ {nid}))

    def set_hidden_nodes(self, hidden):
        self.hidden_nodes = hidden
        self.draw_graph()

    # ── リンクの熱抵抗・熱流量表示 ───────────────────────────

    def link_resistance(self, l):
        if l.calc_mode == "Shape":
            m1 = self.materials[self.nodes[l.node_a].material_name]
            m2 = self.materials[self.nodes[l.node_b].material_name]
            l.resistance = calc_resistance_mm(l.area,l.l1,l.l2,m1,m2,l.use_axis,l.contact_resistance)
        return l.resistance

    def delete_link_items(self, l):
        for item in (l.line_id, l.label_id, l.arrow_id, l.plate_id):
            if item is not None: self.canvas.delete(item)

    def update_link_labels(self, step=None):
        """各リンクに熱抵抗と、解析後は熱流量 [W] とその向きを表示する"""
        if step is None: step = self.time_slider.get()
        for l in self.links:
            if l.label_id is None:
                l.label_id = self.canvas.create_text(0,0,font=("Arial",8),fill="#37474f",justify=tk.CENTER,tags="link_label")
                l.arrow_id = self.canvas.create_line(0,0,0,0,width=3,fill="#d84315",arrow=tk.LAST,
                                                     arrowshape=(12,14,6),tags="link_label")
                l.plate_id = self.canvas.create_rectangle(0,0,0,0,fill="white",outline="",tags="link_label")
            visible = self.link_labels_visible.get()
            for item in (l.label_id, l.plate_id):
                self.canvas.itemconfig(item, state=tk.NORMAL if visible else tk.HIDDEN)
            self.canvas.itemconfig(l.arrow_id, state=tk.HIDDEN)
            if not visible: continue
            x1,y1 = self.get_center(l.node_a); x2,y2 = self.get_center(l.node_b)
            mx,my = (x1+x2)/2,(y1+y2)/2; length = math.hypot(x2-x1,y2-y1) or 1.0
            ux,uy = (x2-x1)/length,(y2-y1)/length
            try:
                r = self.link_resistance(l); text = f"{r:.3g} K/W"
                if self.last_history:
                    q = (self.last_history[l.node_a][step] - self.last_history[l.node_b][step]) / r
                    text += f"\n{abs(q):.3g} W"
                    if abs(q) > 1e-6:
                        d = 8 if q > 0 else -8   # 高温側から低温側へ
                        self.canvas.coords(l.arrow_id, mx-ux*d, my-uy*d, mx+ux*d, my+uy*d)
                        self.canvas.itemconfig(l.arrow_id, state=tk.NORMAL)
            except (ValueError, ZeroDivisionError):
                text = "抵抗エラー"
            self.canvas.itemconfig(l.label_id, text=text)
            # 線に重ならないよう、文字の大きさに応じて線の上側へずらす
            x0,y0,x3,y3 = self.canvas.bbox(l.label_id)
            nx,ny = (uy,-ux) if ux >= 0 else (-uy,ux)
            offset = abs(nx)*(x3-x0)/2 + abs(ny)*(y3-y0)/2 + 7
            self.canvas.coords(l.label_id, mx+nx*offset, my+ny*offset)
            self.canvas.coords(l.plate_id, *self.canvas.bbox(l.label_id))
        # 隣のリンクの下地で隠れないよう、下地 → 矢印 → 文字の順に重ねる
        for key in ("plate_id","arrow_id","label_id"):
            for l in self.links: self.canvas.tag_raise(getattr(l,key))

    # ── 解析 ─────────────────────────────────────────────────

    def model_arrays(self):
        """計算コアに渡す形にモデルを変換する。解析できないモデルなら ValueError"""
        if not self.nodes:
            raise ValueError("ノードが1つもありません")
        nodes = list(self.nodes.values())
        if all(n.fixed_temp is None for n in nodes):
            raise ValueError("固定温度ノードが1つもありません")
        index = {nid:i for i,nid in enumerate(self.nodes)}
        links = [(index[l.node_a], index[l.node_b], self.link_resistance(l)) for l in self.links]
        return nodes, [n.power for n in nodes], [n.fixed_temp for n in nodes], links

    def solve(self):
        try:
            dt    = float(self.ent_dt.get())
            steps = step_count(float(self.ent_total_time.get()), dt)
            nodes, power, fixed, links = self.model_arrays()
            mats  = [self.materials[n.material_name] for n in nodes]
            temps = solve_transient(
                capacity=[m.rho * m.cp * n.volume * MM3_TO_M3 for n,m in zip(nodes,mats)],
                initial=[n.initial_temp for n in nodes],
                power=power, fixed=fixed, links=links, dt=dt, steps=steps)
            self.show_results(temps, dt)
        except Exception as e:
            messagebox.showerror("エラー", str(e))

    def solve_steady_state(self):
        try:
            nodes, power, fixed, links = self.model_arrays()
            floating = floating_nodes(fixed, links)
            if floating:
                raise ValueError("次のノードは固定温度ノードにつながっていないため、定常温度が定まりません:\n"
                                 + ", ".join(nodes[i].name for i in floating))
            self.show_results(solve_steady(power, fixed, links)[np.newaxis, :], None)
        except Exception as e:
            messagebox.showerror("エラー", str(e))

    def show_results(self, temps, dt):
        """temps は (ステップ数+1, ノード数) の配列。定常解析では1行で dt は None"""
        self.last_history = {nid:temps[:,i] for i,nid in enumerate(self.nodes)}; self.last_dt = dt
        # グローバルスケール（全時刻・全ノード）
        self.cmap_t_min = float(temps.min()); self.cmap_t_max = float(temps.max())
        last = len(temps) - 1
        self.time_slider.config(from_=0, to=last, resolution=1)
        self.time_slider.set(last)
        self.draw_colorbar()
        self.draw_graph()
        self.show_step(last)

    # ── ユーティリティ ───────────────────────────────────────

    def export_csv(self):
        if not self.last_history:
            messagebox.showwarning("警告","先に解析を実行してください"); return
        p = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV","*.csv")])
        if not p: return
        import csv
        nids = list(self.last_history.keys())
        with open(p,'w',newline='',encoding='utf-8-sig') as f:
            writer = csv.writer(f)
            if self.last_dt is None:
                writer.writerow(["Node","Temperature [°C]"])
                writer.writerows([self.nodes[nid].name, f"{self.last_history[nid][0]:.4f}"] for nid in nids)
            else:
                writer.writerow(["Time [s]"]+[self.nodes[nid].name for nid in nids])
                for step in range(len(self.last_history[nids[0]])):
                    writer.writerow([f"{step*self.last_dt:.3f}"]+[f"{self.last_history[nid][step]:.4f}" for nid in nids])
        messagebox.showinfo("完了",f"CSVを出力しました:\n{p}")

    def update_mat_list_ui(self):
        self.mat_list.delete(0,tk.END)
        for m in sorted(self.materials.keys()): self.mat_list.insert(tk.END, m)

    def add_material_action(self):
        fields={"名前":"","モード":"Isotropic","k [W/mK]":0.0,"kx":0.0,"ky":0.0,"kz":0.0,"rho [kg/m3]":0.0,"cp [J/kgK]":0.0}
        d=SettingsWindow(self.root,"新規材料追加",fields,combo_list={"モード":["Isotropic","Anisotropic"]})
        self.root.wait_window(d)
        if d.result:
            name=d.result["名前"]
            if not name: return
            if name in self.materials: messagebox.showerror("エラー",f"材料 '{name}' はすでに存在します"); return
            self.materials[name]=Material(name,d.result["k [W/mK]"],d.result["rho [kg/m3]"],d.result["cp [J/kgK]"],
                                          mode=d.result["モード"],kx=d.result["kx"],ky=d.result["ky"],kz=d.result["kz"])
            self.update_mat_list_ui()

    def edit_material_action(self, event=None):
        selected=self.mat_list.curselection()
        if not selected: return
        mat_name=self.mat_list.get(selected[0]); m=self.materials[mat_name]
        fields={"名前":m.name,"モード":m.mode,"k [W/mK]":m.k,"kx":m.kx,"ky":m.ky,"kz":m.kz,"rho [kg/m3]":m.rho,"cp [J/kgK]":m.cp}
        d=SettingsWindow(self.root,f"材料編集: {mat_name}",fields,combo_list={"モード":["Isotropic","Anisotropic"]})
        self.root.wait_window(d)
        if d.result:
            name=d.result["名前"]
            if not name: return
            if name!=mat_name and name in self.materials:
                messagebox.showerror("エラー",f"材料 '{name}' はすでに存在します"); return
            self.clear_results()
            if name!=mat_name:
                for node in self.nodes.values():
                    if node.material_name==mat_name: node.material_name=name
                del self.materials[mat_name]
            self.materials[name]=Material(name,d.result["k [W/mK]"],d.result["rho [kg/m3]"],d.result["cp [J/kgK]"],
                                          mode=d.result["モード"],kx=d.result["kx"],ky=d.result["ky"],kz=d.result["kz"])
            self.update_link_labels()
            self.update_mat_list_ui()

    def delete_material_action(self):
        selected=self.mat_list.curselection()
        if not selected: messagebox.showwarning("警告","削除する材料をリストから選択してください"); return
        mat_name=self.mat_list.get(selected[0])
        in_use=[n.name for n in self.nodes.values() if n.material_name==mat_name]
        if in_use: messagebox.showerror("エラー",f"この材料はノード({', '.join(in_use)})で使用中のため削除できません"); return
        if messagebox.askyesno("確認",f"材料 '{mat_name}' を削除しますか？"):
            del self.materials[mat_name]; self.update_mat_list_ui()

    def on_double_click(self, event):
        item,itype=self.get_at(event.x,event.y)
        if itype=="node":
            n=self.nodes[item]
            fields={"名前":n.name,"発熱[W]":n.power,"固定温度":n.fixed_temp if n.fixed_temp is not None else "",
                    "初期温度[℃]":n.initial_temp,"体積[mm3]":n.volume,"材料":n.material_name}
            d=SettingsWindow(self.root,"ノード設定",fields,combo_list={"材料":list(self.materials.keys())})
            self.root.wait_window(d)
            if d.result:
                self.clear_results()
                n.name=d.result["名前"]; n.power=float(d.result["発熱[W]"])
                n.fixed_temp=float(d.result["固定温度"]) if d.result["固定温度"] not in (None,"") else None
                n.initial_temp=float(d.result["初期温度[℃]"]); n.volume=float(d.result["体積[mm3]"])
                n.material_name=d.result["材料"]
                self.canvas.itemconfig(item, fill="#ffecb3" if n.fixed_temp is not None else "#e1f5fe")
                self.canvas.itemconfig(n.text_id, text=n.name)
                self.update_link_labels()
        elif itype=="link":
            for l in self.links:
                if l.line_id==item:
                    d=LinkSettingsWindow(self.root,l,self.materials,self.nodes); self.root.wait_window(d)
                    if d.result: self.clear_results(); self.update_link_labels()

    def delete_item(self, event=None):
        # 入力欄での文字削除をノード削除と取り違えない
        if event is not None and isinstance(event.widget,(tk.Entry,ttk.Entry)): return
        if not self.selected_item: return
        it,ty=self.selected_item
        self.clear_results()
        if ty=="node":
            for l in self.links:
                if l.node_a==it or l.node_b==it: self.delete_link_items(l)
            self.links=[l for l in self.links if l.node_a!=it and l.node_b!=it]
            node=self.nodes[it]
            if node.temp_text_id: self.canvas.delete(node.temp_text_id)
            self.canvas.delete(node.text_id); self.canvas.delete(it); del self.nodes[it]
        elif ty=="link":
            for l in self.links:
                if l.line_id==it: self.delete_link_items(l)
            self.links=[l for l in self.links if l.line_id!=it]
        self.selected_item=None

    def on_click(self, event):
        for nid in self.nodes: self.canvas.itemconfig(nid,outline="black",width=1)
        it,ty=self.get_at(event.x,event.y)
        self.selected_item=(it,ty) if it else None
        if it:
            if ty=="node": self.canvas.itemconfig(it,outline="red",width=2)
        else:
            self.clear_results()
            used={n.name for n in self.nodes.values()}; i=0
            while f"N{i}" in used: i+=1
            name=f"N{i}"
            nid=self.canvas.create_rectangle(event.x-30,event.y-20,event.x+30,event.y+20,fill="#e1f5fe",tags="node")
            tid=self.canvas.create_text(event.x,event.y-4,text=name)
            node=ThermalNode(nid,name); node.text_id=tid; self.nodes[nid]=node

    def on_drag(self, event):
        if self.selected_item and self.selected_item[1]=="node":
            nid=self.selected_item[0]
            self.canvas.coords(nid,event.x-30,event.y-20,event.x+30,event.y+20)
            cx,cy=self.get_center(nid)
            self.canvas.coords(self.nodes[nid].text_id,cx,cy-4)
            if self.nodes[nid].temp_text_id: self.canvas.coords(self.nodes[nid].temp_text_id,cx,cy+12)
            self.update_all_lines()

    def start_conn(self, event):
        it,ty=self.get_at(event.x,event.y)
        if ty=="node":
            self.connection_start=it; x,y=self.get_center(it)
            self.temp_line=self.canvas.create_line(x,y,event.x,event.y,dash=(4,4),fill="red")

    def draw_conn(self, event):
        if self.temp_line:
            x,y=self.get_center(self.connection_start); self.canvas.coords(self.temp_line,x,y,event.x,event.y)

    def end_conn(self, event):
        if self.temp_line: self.canvas.delete(self.temp_line); self.temp_line=None
        it,ty=self.get_at(event.x,event.y)
        if self.connection_start and ty=="node" and it!=self.connection_start:
            lid=self.canvas.create_line(0,0,0,0,width=3,fill="#607d8b",tags="link")
            self.links.append(ThermalLink(lid,self.connection_start,it)); self.clear_results()
            self.update_all_lines(); self.canvas.tag_lower(lid)
        self.connection_start=None

    def get_at(self, x, y):
        for n in self.canvas.find_overlapping(x-2,y-2,x+2,y+2):
            if "node" in self.canvas.gettags(n): return n,"node"
        for l in self.canvas.find_overlapping(x-5,y-5,x+5,y+5):
            if "link" in self.canvas.gettags(l): return l,"link"
        # 熱抵抗などの表示をクリックしたときも、そのリンクを選ぶ
        for item in self.canvas.find_overlapping(x-2,y-2,x+2,y+2):
            for l in self.links:
                if item in (l.label_id,l.arrow_id,l.plate_id): return l.line_id,"link"
        return None,None

    def get_center(self, nid):
        c=self.canvas.coords(nid); return (c[0]+c[2])/2,(c[1]+c[3])/2

    def update_all_lines(self):
        for l in self.links:
            x1,y1=self.get_center(l.node_a); x2,y2=self.get_center(l.node_b)
            self.canvas.coords(l.line_id,x1,y1,x2,y2)
        self.update_link_labels()

    def save_model(self):
        data={"materials":{n:vars(m) for n,m in self.materials.items()},"nodes":[],"links":[],"_unit":"mm"}
        for nid,n in self.nodes.items():
            c=self.canvas.coords(nid); d=vars(n).copy()
            d.pop('canvas_id'); d.pop('text_id'); d.pop('temp_text_id')
            d['x'],d['y']=(c[0]+c[2])/2,(c[1]+c[3])/2; data["nodes"].append(d)
        for l in self.links:
            d=vars(l).copy(); d.pop('line_id'); d.pop('label_id'); d.pop('arrow_id'); d.pop('plate_id')
            d['a_idx']=list(self.nodes.keys()).index(l.node_a)
            d['b_idx']=list(self.nodes.keys()).index(l.node_b); data["links"].append(d)
        p=filedialog.asksaveasfilename(defaultextension=".json")
        if p:
            with open(p,'w',encoding='utf-8') as f: json.dump(data,f,indent=2,ensure_ascii=False)

    def load_model(self):
        p=filedialog.askopenfilename(filetypes=[("JSON","*.json")])
        if not p: return
        # 現在のモデルを消す前に、ファイルの内容を確認する
        try:
            with open(p,'r',encoding='utf-8') as f: data=json.load(f)
            materials={n:Material(**v) for n,v in data["materials"].items()}
            for nd in data["nodes"]:
                if nd["material_name"] not in materials: raise ValueError(f"材料 '{nd['material_name']}' が定義されていません")
                nd["name"], nd["x"], nd["y"]
            for ld in data["links"]:
                if not all(0<=ld[k]<len(data["nodes"]) for k in ("a_idx","b_idx")): raise ValueError("接続先のノードがありません")
        except (OSError,ValueError,KeyError,TypeError,AttributeError) as e:
            messagebox.showerror("エラー",f"モデルを読み込めませんでした: {e}"); return
        if data.get("_unit","m")!="mm":
            if not messagebox.askyesno("単位不一致","mm単位として読み込みますか？"): return
        self.clear_results()
        self.canvas.delete("all"); self.nodes={}; self.links=[]; self.selected_item=None; self.hidden_nodes=set()
        self.materials=materials; self.update_mat_list_ui()
        new_ids=[]
        for nd in data["nodes"]:
            x,y=nd.pop('x'),nd.pop('y')
            nid=self.canvas.create_rectangle(x-30,y-20,x+30,y+20,fill="#e1f5fe",tags="node")
            tid=self.canvas.create_text(x,y-4,text=nd['name'])
            obj=ThermalNode(nid,nd['name'])
            for k,v in nd.items(): setattr(obj,k,v)
            obj.text_id=tid; obj.temp_text_id=None; self.nodes[nid]=obj; new_ids.append(nid)
            if obj.fixed_temp is not None: self.canvas.itemconfig(nid,fill="#ffecb3")
        for ld in data["links"]:
            a_nid,b_nid=new_ids[ld.pop('a_idx')],new_ids[ld.pop('b_idx')]
            lid=self.canvas.create_line(0,0,0,0,width=3,fill="#607d8b",tags="link")
            obj=ThermalLink(lid,a_nid,b_nid)
            for k,v in ld.items():
                if k not in ['node_a','node_b','line_id']: setattr(obj,k,v)
            self.links.append(obj)
        self.update_all_lines(); self.canvas.tag_lower("link")


class SettingsWindow(Toplevel):
    def __init__(self, parent, title, fields, combo_list=None):
        super().__init__(parent)
        self.title(title); self.result,self.entries=None,{}; self.grab_set()
        for i,(l,v) in enumerate(fields.items()):
            tk.Label(self,text=l).grid(row=i,column=0,padx=10,pady=5)
            if combo_list and l in combo_list:
                e=ttk.Combobox(self,values=combo_list[l],state="readonly"); e.set(v)
                if l=="モード": e.bind("<<ComboboxSelected>>",self.toggle_anisotropic_fields)
            else:
                e=tk.Entry(self); e.insert(0,str(v))
            e.grid(row=i,column=1,padx=10,pady=5); self.entries[l]=e
        if "モード" in self.entries: self.toggle_anisotropic_fields()
        tk.Button(self,text="OK",command=self.on_ok,width=10).grid(row=len(fields),columnspan=2,pady=10)

    def toggle_anisotropic_fields(self, event=None):
        is_aniso=(self.entries["モード"].get()=="Anisotropic")
        if "k [W/mK]" in self.entries: self.entries["k [W/mK]"].config(state="disabled" if is_aniso else "normal")
        for key in ["kx","ky","kz"]:
            if key in self.entries: self.entries[key].config(state="normal" if is_aniso else "disabled")

    def on_ok(self):
        try:
            res={}
            for l,e in self.entries.items():
                val=e.get()
                if l in ["名前","材料","モード"]: res[l]=val
                elif l=="固定温度" and val=="": res[l]=None
                else: res[l]=float(val)
            self.result=res; self.destroy()
        except ValueError: messagebox.showerror("Error","数値入力に誤りがあります")

if __name__ == "__main__":
    root=tk.Tk(); root.geometry("1350x750")
    app=ThermalEditor(root); root.mainloop()
