import tkinter as tk
from tkinter import messagebox, Toplevel, ttk, filedialog
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.cm as mcm
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import json

# --- 単位変換係数 ---
MM_TO_M   = 1e-3
MM2_TO_M2 = 1e-6
MM3_TO_M3 = 1e-9

CMAP_NAME = "coolwarm"   # 青(冷)→赤(熱)

# --- データモデル ---
class Material:
    def __init__(self, name, k, rho, cp, mode="Isotropic", kx=None, ky=None, kz=None):
        self.name = name
        self.mode = mode
        self.k   = float(k)
        self.kx  = float(kx) if kx is not None else float(k)
        self.ky  = float(ky) if ky is not None else float(k)
        self.kz  = float(kz) if kz is not None else float(k)
        self.rho = float(rho)
        self.cp  = float(cp)

    def get_k(self, axis="Default"):
        if self.mode == "Isotropic" or axis == "Default": return self.k
        if axis == "X": return self.kx
        if axis == "Y": return self.ky
        if axis == "Z": return self.kz
        return self.k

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
        self.node_a    = node_a
        self.node_b    = node_b
        self.resistance = 1.0
        self.calc_mode  = "Direct"
        self.use_axis   = "Default"
        self.area  = 100.0
        self.l1    = 5.0
        self.l2    = 5.0
        self.contact_resistance = 0.0  # [m²K/W]


# --- 熱抵抗計算ヘルパー ---
def calc_resistance_mm(area_mm2, l1_mm, l2_mm, mat1, mat2, axis="Default", contact_resistance=0.0):
    a  = area_mm2 * MM2_TO_M2
    l1 = l1_mm    * MM_TO_M
    l2 = l2_mm    * MM_TO_M
    r1 = l1 / (mat1.get_k(axis) * a)
    r2 = l2 / (mat2.get_k(axis) * a)
    rc = contact_resistance / a if contact_resistance > 0 else 0.0
    return r1 + rc + r2


# --- カラーマップユーティリティ ---
def temp_to_hex(temp, t_min, t_max):
    cmap = mcm.get_cmap(CMAP_NAME)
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
                a_m2 = a * MM2_TO_M2
                r1 = (l1*MM_TO_M)/(m1.get_k(axis)*a_m2)
                r2 = (l2*MM_TO_M)/(m2.get_k(axis)*a_m2)
                r_c = rc/a_m2 if rc > 0 else 0.0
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
        self.last_history = None; self.last_dt = None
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
        tk.Button(toolbar, text="CSV出力", command=self.export_csv, bg="#388E3C", fg="white").pack(side=tk.LEFT, padx=5)
        self.colormap_visible = tk.BooleanVar(value=True)
        tk.Checkbutton(toolbar, text="カラーマップ表示", variable=self.colormap_visible,
                       bg="#eceff1", command=self.toggle_colormap).pack(side=tk.LEFT, padx=10)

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
        self.graph_panel.pack(fill=tk.BOTH, expand=True)
        self.fig, self.ax = plt.subplots(figsize=(4, 3.5), dpi=100)
        self.graph_canvas = FigureCanvasTkAgg(self.fig, master=self.graph_panel)
        self.graph_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        # カラーバー
        self.cbar_panel = tk.LabelFrame(self.right_panel, text="温度スケール [°C]")
        self.cbar_panel.pack(fill=tk.X, padx=5, pady=(0,3))
        self.cbar_fig, self.cbar_ax = plt.subplots(figsize=(4, 0.45), dpi=100)
        self.cbar_fig.subplots_adjust(left=0.05, right=0.95, top=0.85, bottom=0.4)
        self.cbar_canvas = FigureCanvasTkAgg(self.cbar_fig, master=self.cbar_panel)
        self.cbar_canvas.get_tk_widget().pack(fill=tk.X)

        # 時刻スライダー
        self.slider_frame = tk.LabelFrame(self.right_panel, text="時刻スライダー")
        self.slider_frame.pack(fill=tk.X, padx=5, pady=(0,5))
        self.time_slider = tk.Scale(self.slider_frame, orient=tk.HORIZONTAL,
                                    from_=0, to=1, resolution=1, command=self.on_slider_change)
        self.time_slider.pack(fill=tk.X, padx=5)
        self.lbl_time = tk.Label(self.slider_frame, text="時刻: --- s", font=("Arial",9))
        self.lbl_time.pack()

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

    def toggle_colormap(self):
        if not self.last_history: return
        if self.colormap_visible.get():
            self.apply_colormap(self.time_slider.get())
        else:
            self.clear_colormap()

    def draw_colorbar(self):
        self.cbar_ax.clear()
        norm = mcolors.Normalize(vmin=self.cmap_t_min, vmax=self.cmap_t_max)
        cb = plt.colorbar(mcm.ScalarMappable(norm=norm, cmap=mcm.get_cmap(CMAP_NAME)),
                          cax=self.cbar_ax, orientation="horizontal")
        cb.set_label("Temperature [°C]", fontsize=8)
        cb.ax.tick_params(labelsize=7)
        self.cbar_canvas.draw()

    def on_slider_change(self, val):
        if not self.last_history: return
        step = int(float(val))
        self.lbl_time.config(text=f"時刻: {step * self.last_dt:.1f} s")
        if self.colormap_visible.get():
            self.apply_colormap(step)

    # ── 解析 ─────────────────────────────────────────────────

    def solve(self):
        try:
            total_time = float(self.ent_total_time.get())
            dt         = float(self.ent_dt.get())
            steps      = int(total_time / dt)
            if not self.nodes:
                messagebox.showerror("エラー","ノードが1つもありません"); return
            if total_time <= 0 or dt <= 0:
                messagebox.showerror("エラー","解析時間とdtは正の値を入力してください"); return
            if not [n for n in self.nodes.values() if n.fixed_temp is not None]:
                messagebox.showerror("エラー","固定温度ノードが1つもありません"); return

            for l in self.links:
                if l.calc_mode == "Shape":
                    m1 = self.materials[self.nodes[l.node_a].material_name]
                    m2 = self.materials[self.nodes[l.node_b].material_name]
                    l.resistance = calc_resistance_mm(l.area,l.l1,l.l2,m1,m2,l.use_axis,l.contact_resistance)

            unknowns = [nid for nid,n in self.nodes.items() if n.fixed_temp is None]
            id_map   = {nid:i for i,nid in enumerate(unknowns)}
            n_unk    = len(unknowns)
            T = np.array([float(self.nodes[nid].initial_temp) for nid in unknowns], dtype=float)
            Cap = np.array([self.materials[self.nodes[nid].material_name].rho
                            * self.materials[self.nodes[nid].material_name].cp
                            * self.nodes[nid].volume * MM3_TO_M3 for nid in unknowns], dtype=float)
            history = {nid:[self.nodes[nid].initial_temp] for nid in self.nodes}

            for _ in range(steps):
                A = np.zeros((n_unk,n_unk)); b = np.zeros(n_unk)
                for i, nid in enumerate(unknowns):
                    A[i][i] += Cap[i]/dt; b[i] += (Cap[i]/dt)*T[i]
                    b[i] += self.nodes[nid].power
                    for l in self.links:
                        other = l.node_b if l.node_a==nid else (l.node_a if l.node_b==nid else None)
                        if other is None: continue
                        g = 1.0/l.resistance
                        A[i][i] += g
                        if other in id_map: A[i][id_map[other]] -= g
                        else: b[i] += self.nodes[other].fixed_temp * g
                T = np.linalg.solve(A, b)
                for nid in self.nodes:
                    history[nid].append(T[id_map[nid]] if nid in id_map else self.nodes[nid].fixed_temp)

            self.last_history = history; self.last_dt = dt

            # グローバルスケール（全時刻・全ノード）
            all_temps = [t for h in history.values() for t in h]
            self.cmap_t_min = min(all_temps); self.cmap_t_max = max(all_temps)

            # グラフ
            self.ax.clear()
            for nid, h_data in history.items():
                self.ax.plot(np.arange(len(h_data))*dt, h_data, label=self.nodes[nid].name)
            self.ax.set_title("Thermal Transient Analysis (Implicit)")
            self.ax.set_xlabel("Time [s]"); self.ax.set_ylabel("Temperature [°C]")
            self.ax.legend(fontsize=7); self.ax.grid(True)
            self.graph_canvas.draw()

            # カラーバー・スライダー・カラーマップ
            self.draw_colorbar()
            self.time_slider.config(from_=0, to=steps, resolution=1)
            self.time_slider.set(steps)
            self.lbl_time.config(text=f"時刻: {steps*dt:.1f} s")
            if self.colormap_visible.get():
                self.apply_colormap(steps)

        except Exception as e:
            messagebox.showerror("Error", str(e))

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
            if name!=mat_name:
                for node in self.nodes.values():
                    if node.material_name==mat_name: node.material_name=name
                del self.materials[mat_name]
            self.materials[name]=Material(name,d.result["k [W/mK]"],d.result["rho [kg/m3]"],d.result["cp [J/kgK]"],
                                          mode=d.result["モード"],kx=d.result["kx"],ky=d.result["ky"],kz=d.result["kz"])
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
                n.name=d.result["名前"]; n.power=float(d.result["発熱[W]"])
                n.fixed_temp=float(d.result["固定温度"]) if d.result["固定温度"] not in (None,"") else None
                n.initial_temp=float(d.result["初期温度[℃]"]); n.volume=float(d.result["体積[mm3]"])
                n.material_name=d.result["材料"]
                self.canvas.itemconfig(item, fill="#ffecb3" if n.fixed_temp is not None else "#e1f5fe")
                self.canvas.itemconfig(n.text_id, text=n.name)
        elif itype=="link":
            for l in self.links:
                if l.line_id==item:
                    d=LinkSettingsWindow(self.root,l,self.materials,self.nodes); self.root.wait_window(d)

    def delete_item(self, event=None):
        if not self.selected_item: return
        it,ty=self.selected_item
        if ty=="node":
            for l in self.links:
                if l.node_a==it or l.node_b==it: self.canvas.delete(l.line_id)
            self.links=[l for l in self.links if l.node_a!=it and l.node_b!=it]
            node=self.nodes[it]
            if node.temp_text_id: self.canvas.delete(node.temp_text_id)
            self.canvas.delete(node.text_id); self.canvas.delete(it); del self.nodes[it]
        elif ty=="link":
            self.canvas.delete(it); self.links=[l for l in self.links if l.line_id!=it]
        self.selected_item=None

    def on_click(self, event):
        for nid in self.nodes: self.canvas.itemconfig(nid,outline="black",width=1)
        it,ty=self.get_at(event.x,event.y)
        self.selected_item=(it,ty) if it else None
        if it:
            if ty=="node": self.canvas.itemconfig(it,outline="red",width=2)
        else:
            nid=self.canvas.create_rectangle(event.x-30,event.y-20,event.x+30,event.y+20,fill="#e1f5fe",tags="node")
            tid=self.canvas.create_text(event.x,event.y-4,text=f"N{len(self.nodes)}")
            node=ThermalNode(nid,f"N{len(self.nodes)}"); node.text_id=tid; self.nodes[nid]=node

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
            self.links.append(ThermalLink(lid,self.connection_start,it))
            self.update_all_lines(); self.canvas.tag_lower(lid)

    def get_at(self, x, y):
        for n in self.canvas.find_overlapping(x-2,y-2,x+2,y+2):
            if "node" in self.canvas.gettags(n): return n,"node"
        for l in self.canvas.find_overlapping(x-5,y-5,x+5,y+5):
            if "link" in self.canvas.gettags(l): return l,"link"
        return None,None

    def get_center(self, nid):
        c=self.canvas.coords(nid); return (c[0]+c[2])/2,(c[1]+c[3])/2

    def update_all_lines(self):
        for l in self.links:
            x1,y1=self.get_center(l.node_a); x2,y2=self.get_center(l.node_b)
            self.canvas.coords(l.line_id,x1,y1,x2,y2)

    def save_model(self):
        data={"materials":{n:vars(m) for n,m in self.materials.items()},"nodes":[],"links":[],"_unit":"mm"}
        for nid,n in self.nodes.items():
            c=self.canvas.coords(nid); d=vars(n).copy()
            d.pop('canvas_id'); d.pop('text_id'); d.pop('temp_text_id')
            d['x'],d['y']=(c[0]+c[2])/2,(c[1]+c[3])/2; data["nodes"].append(d)
        for l in self.links:
            d=vars(l).copy(); d.pop('line_id')
            d['a_idx']=list(self.nodes.keys()).index(l.node_a)
            d['b_idx']=list(self.nodes.keys()).index(l.node_b); data["links"].append(d)
        p=filedialog.asksaveasfilename(defaultextension=".json")
        if p:
            with open(p,'w') as f: json.dump(data,f,indent=2)

    def load_model(self):
        p=filedialog.askopenfilename(filetypes=[("JSON","*.json")])
        if not p: return
        with open(p,'r') as f: data=json.load(f)
        self.canvas.delete("all"); self.nodes={}; self.links=[]
        if data.get("_unit","m")!="mm":
            if not messagebox.askyesno("単位不一致","mm単位として読み込みますか？"): return
        self.materials={n:Material(**v) for n,v in data["materials"].items()}; self.update_mat_list_ui()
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
            try:
                a_nid,b_nid=new_ids[ld.pop('a_idx')],new_ids[ld.pop('b_idx')]
                lid=self.canvas.create_line(0,0,0,0,width=3,fill="#607d8b",tags="link")
                obj=ThermalLink(lid,a_nid,b_nid)
                for k,v in ld.items():
                    if k not in ['node_a','node_b','line_id']: setattr(obj,k,v)
                self.links.append(obj)
            except: continue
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
        except: messagebox.showerror("Error","数値入力に誤りがあります")

if __name__ == "__main__":
    root=tk.Tk(); root.geometry("1350x750")
    app=ThermalEditor(root); root.mainloop()
