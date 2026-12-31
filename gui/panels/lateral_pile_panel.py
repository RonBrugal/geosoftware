"""Lateral pile response, capacity and translating pile groups."""
from typing import ClassVar

from gui.hover_help import action_button, column_help, describe, input_cell
from gui.panels.boring_panel import BoringPanel
from gui.plots import draw_lateral_pile
from gui.qt import QtWidgets as W
from gui.widgets import Field
from lateral_pile import LateralPileCapacity, LateralPileGroup
from lateral_soil import sand_k

MODEL_LABELS = {
    'api_sand': 'API sand', 'reese_sand': 'Reese sand',
    'soft_clay': 'Matlock soft clay', 'stiff_clay': 'Dry stiff clay',
    'modified_stiff_clay': 'Modified dry stiff clay',
    'wet_stiff_clay': 'Wet stiff clay', 'elastic': 'Elastic',
    'custom': 'Custom p–y', 'liquefied': 'Liquefied sand',
}


def _pairs(text):
    points = []
    for pair in text.split():
        parts = pair.split(',')
        if len(parts) != 2:
            raise ValueError("Enter number pairs separated by spaces, e.g. 0,0 0.1,300")
        points.append(tuple(map(float, parts)))
    return points


class ProfileEditor(W.QDialog):
    columns: ClassVar[list[tuple[str, str]]] = [('model', 'Soil law'), ('thickness', 'Layer ft'), ('gamma', 'γ pcf'),
               ('gamma_sat', 'γ sat pcf'), ('phi', 'φ deg'), ('c', 'Su psf'),
               ('epsilon50', 'ε50'), ('k_py', 'k pci'), ('ks', 'K lb/ft²'),
               ('ks_gradient', 'K slope lb/ft³'), ('py', 'p–y pairs')]

    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle("Lateral pile inputs")
        self.resize(1060, 440)
        box = W.QVBoxLayout(self)
        box.addWidget(W.QLabel("Manual layers start at grade. The last layer continues to the toe. "
                               "Enter bulk weights and use the water setting on the main form."))
        self.table = W.QTableWidget(0, len(self.columns))
        self.table.setHorizontalHeaderLabels([label for _, label in self.columns])
        self.table.setToolTip("Enter layers from grade downward. The last layer extends to the pile toe.")
        column_help(self.table, [
            "Choose the p–y curve relating pile movement to soil reaction in this layer.",
            "Vertical thickness of the soil layer.",
            "Bulk unit weight of soil above water.",
            "Saturated unit weight below the water table.",
            "Angle of internal friction for granular soil.",
            "Undrained shear strength of clay.",
            "Axial strain at half the peak deviator stress.",
            "Initial subgrade modulus parameter for sand springs.",
            "Subgrade modulus for the linear spring model.",
            "Change in subgrade modulus per unit depth.",
            "Enter space-separated movement,resistance pairs in ft and lb/ft.",
        ])
        for j, width in enumerate((168, 77, 66, 75, 58, 68, 66, 66, 86, 108, 161)):
            self.table.setColumnWidth(j, width)
        box.addWidget(self.table)
        bar = W.QHBoxLayout()
        for label, callback in [('Add layer', self.add_row), ('Remove selected', self.remove_row)]:
            button = action_button(label)
            button.clicked.connect(callback)
            bar.addWidget(button)
        box.addLayout(bar)
        box.addWidget(W.QLabel("Custom p–y pairs use movement in ft and resistance in lb/ft. "
                               "Separate pairs with spaces, e.g. 0,0 0.01,250 0.1,700."))
        box.addWidget(W.QLabel("Optional inputs below apply to either soil source. Leave unused fields blank."))
        form = W.QFormLayout()
        self.entries = {}
        descriptions = {
            "moment_curvature": "Define nonlinear bending with space-separated curvature,moment pairs.",
            "soil_movement": "Enter depth,lateral movement pairs for imposed ground deformation.",
            "distributed_load": "Enter depth,load pairs for lateral force per unit pile length.",
            "rows": "Enter pile count,resistance multiplier pairs for successive group rows.",
        }
        for key, label in [('moment_curvature', 'Section pairs (curvature 1/ft, moment lb-ft)'),
                           ('soil_movement', 'Ground movement (depth from head ft, movement ft)'),
                           ('distributed_load', 'Distributed load (depth from head ft, lb/ft)'),
                           ('rows', 'Group rows (pile count, p-multiplier)')]:
            self.entries[key] = W.QLineEdit()
            form.addRow(label, self.entries[key])
            describe(self.entries[key], descriptions[key], form.labelForField(self.entries[key]))
        box.addLayout(form)
        done = action_button("Done")
        done.clicked.connect(self.accept)
        box.addWidget(done)
        self.add_row()

    def add_row(self):
        i = self.table.rowCount()
        self.table.insertRow(i)
        model = W.QComboBox()
        for key, name in MODEL_LABELS.items():
            model.addItem(name, key)
        describe(model, self.table.horizontalHeaderItem(0).toolTip())
        self.table.setCellWidget(i, 0, model)
        for j, val in enumerate(('40', '120', '', '32', '', '0.01', '', '', '', ''), 1):
            self.table.setItem(i, j, input_cell(self.table, j, val))

    def remove_row(self):
        i = self.table.currentRow()
        if i >= 0:
            self.table.removeRow(i)

    def layers(self):
        out = []
        for i in range(self.table.rowCount()):
            lay = dict(model=self.table.cellWidget(i, 0).currentData())
            for j, (key, _) in enumerate(self.columns[1:], 1):
                value = self.table.item(i, j).text().strip()
                if value:
                    lay[key] = _pairs(value) if key == 'py' else float(value)
            if 'thickness' not in lay or 'gamma' not in lay:
                raise ValueError(f"Layer {i+1} needs a thickness and weight.")
            out.append(lay)
        return out


class LateralPilePanel(BoringPanel):
    title = "Lateral Pile Capacity (p-y method)"

    def __init__(self, window=None, parent=None):
        super().__init__(window, parent)
        if not hasattr(self, "pages"):
            self.findChild(W.QSplitter).setSizes([415, 785])

    def extra_left_widgets(self):
        self.editor = ProfileEditor(self)
        button = action_button("Edit layers, section and group…")
        button.clicked.connect(self.editor.exec)
        widgets = super().extra_left_widgets()
        def update():
            v = self.form.values()
            widgets[0].setVisible(v['source'] == 'boring')
            self.form.set_row_visible('gwt_depth', v['water'] == 'depth')
            self.form.set_row_visible('applied_moment', v['head_fixity'] == 'free')
            self.form.set_row_visible('lateral_load', v['mode'] != 'movement')
            self.form.set_row_visible('head_in', v['mode'] == 'movement')
            for field in ('service', 'rotation', 'bending', 'shear', 'factor'):
                self.form.set_row_visible(field, v['mode'] == 'capacity')
        for name in ('source', 'mode', 'water', 'head_fixity'):
            self.form.on_choice_changed(name, update)
        update()
        return widgets+[button]

    def fields(self):
        def choice(key, label, *options):
            return Field(key, label, kind='choice', choices=options)
        return [
            choice('source', 'Soil profile', ('SPT boring', 'boring'), ('Manual layers', 'manual')),
            choice('mode', 'Analysis', ('Head shear', 'load'), ('Head movement', 'movement'),
                   ('Capacity sweep', 'capacity')),
            Field('pile_diameter', 'Pile width', 1.5, 'ft', minimum=.25, maximum=12, step=.25),
            Field('pile_length', 'Total pile length', 40., 'ft', minimum=1, maximum=300),
            Field('free_length', 'Length above grade', 0., 'ft'),
            choice('head_fixity', 'Head', ('Free', 'free'), ('Fixed', 'fixed')),
            Field('lateral_load', 'Shear / sweep maximum', 20000, 'lb', step=1000),
            Field('head_in', 'Head movement', 1., 'in', minimum=-100., step=.1),
            Field('applied_moment', 'Constant head moment', 0., 'lb-ft', minimum=-1e9),
            Field('axial_load', 'Thrust per pile', 0., 'lb', minimum=-1e9),
            Field('EI', 'EI (0 = concrete)', 0., 'lb-ft²', maximum=1.e13, decimals=0, step=1.e7),
            choice('water', 'Groundwater', ('Boring / manual dry', 'inherit'),
                   ('Dry', 'dry'), ('Depth below grade', 'depth')),
            Field('gwt_depth', 'Water depth (0 = grade)', 0., 'ft'),
            choice('loading', 'Spring envelope', ('Static', 'static'), ('Cyclic', 'cyclic')),
            choice('georgiadis', 'Layer depth', ('Actual', False), ('Georgiadis', True)),
            Field('n_nodes', 'Nodes', 121, kind='int', minimum=21, maximum=1001, step=10),
            Field('service', 'Movement limit (0 = off)', 0., 'in', step=.1),
            Field('rotation', 'Rotation limit (0 = off)', 0., 'rad', decimals=5, step=.001),
            Field('bending', 'Bending limit (0 = off)', 0., 'lb-ft', step=10000),
            Field('shear', 'Shear limit (0 = off)', 0., 'lb', step=1000),
            Field('factor', 'Strength safety factor', 1., minimum=1, step=.1),
        ]

    def compute(self, v):
        manual = v.get('source') == 'manual'
        mode = v.get('mode', 'load')
        bid = None if manual else self.current_boring()
        if not manual and bid is None:
            raise ValueError("Select manual layers or build an SPT boring.")
        entries = self.editor.entries if hasattr(self, 'editor') else {}
        extras = {k: _pairs(e.text()) for k, e in entries.items() if e.text().strip()}
        rows = extras.pop('rows', [])
        head = v.get('head_in', 0.)/12 if mode == 'movement' else None
        opts = dict(pile_diameter=v['pile_diameter'], pile_length=v['pile_length'],
                    lateral_load=v['lateral_load'] if mode == 'load' and not rows else 0.,
                    head_fixity=v['head_fixity'], EI=v['EI'] or None,
                    applied_moment=v['applied_moment'] if v['head_fixity'] == 'free' else 0.,
                    n_nodes=v['n_nodes'], head_displacement=None if rows else head,
                    loading=v.get('loading', 'static'), axial_load=v.get('axial_load', 0.),
                    free_length=v.get('free_length', 0.), georgiadis=v.get('georgiadis', False),
                    **extras)
        if v.get('water') != 'inherit':
            opts['gwt_depth'] = None if v.get('water') == 'dry' else v['gwt_depth']
        if manual:
            pile = LateralPileCapacity(layers=self.editor.layers(), **opts)
        else:
            pile = LateralPileCapacity.from_borings_data(self.window_ref.borings_data, bid, **opts)
        lines = []
        if rows:
            if mode == 'capacity' or any(not n.is_integer() for n, _ in rows):
                raise ValueError("Use integer row counts and head shear or movement for groups.")
            group = LateralPileGroup([(pile, int(n), f) for n, f in rows])
            g = group.solve(**({'head_displacement': head} if head is not None
                               else {'lateral_load': v['lateral_load']}))
            lines.append(f"Group shear {g['P']/1000:.3f} kip. Plot shows pile with largest |M|.")
            lines.extend(f"Row {i} · {a['count']} piles · {a['row_load_lb']/1000:.3f} kip total"
                         for i, a in enumerate(g['rows'], 1))
            result = dict(max((row['pile'] for row in g['rows']), key=lambda r: abs(r['M_max'])))
            result['group_rows'] = g['rows']
        elif mode == 'capacity':
            data = pile.capacity(v['lateral_load'], service_limit_in=v['service'] or None,
                                 rotation_limit=v['rotation'] or None, moment_limit=v['bending'] or None,
                                 shear_limit=v['shear'] or None, safety_factor=v['factor'])
            result = pile.load_deflection([data['curve'][-1]['load_lb']])[0]
            result['capacity'] = data
            lines.append("Selected criteria only. Plot shows the last balanced load.")
            if data['governing']:
                lines.append(f"Limiting load {data['allowable_lb']/1000:.3f} kip · {data['governing']}")
            else:
                lines.append("No governing load established within the sweep.")
            for key, val in data['limits_lb'].items():
                name = "Plastic soil bound only" if key == 'soil' else key
                lines.append(f"{name} = {val/1000:.3f} kip")
            if data['unreached']:
                lines.append("Unreached limits · " + ", ".join(data['unreached']))
            if data['stop_reason']:
                lines.append(data['stop_reason'])
        else:
            result = pile.solve()
        lines += [(f"Head {result['y_head_in']:.4f} in · shear {result['P']/1000:.3f} kip · "
                  f"rotation {result['slope'][0]:.6g} rad"),
                  (f"Head M {result['M_head']/1000:.2f} kip-ft · peak M {result['M_max']/1000:.2f} kip-ft "
                  f"at {result['M_max_depth']:.2f} ft · peak shear {result['V_max']/1000:.2f} kip"),
                  f"Balance errors {result['force_error_lb']:.3g} lb, {result['moment_error_lb_ft']:.3g} lb-ft",
                  "Dry" if pile.gwt_depth is None else f"Water depth {pile.gwt_depth:g} ft"]
        for lay in pile.layers:
            desc = f"{lay['top']:g} ft · {MODEL_LABELS[lay['model']]} · γ {lay['gamma']:g} pcf"
            if 'sand' in lay['model']:
                ks = [lay['k_py'] or sand_k(lay['phi'], wet) for wet in (False, True)]
                desc += f" · φ {lay['phi']:g}° · dry/wet k {ks[0]:g}/{ks[1]:g} pci"
            elif 'clay' in lay['model']:
                desc += f" · Su {lay['c']:g} psf · ε50 {lay['epsilon50']:g}"
            elif lay['model'] == 'elastic':
                desc += f" · K {lay.get('ks', 0):g} lb/ft² + {lay.get('ks_gradient', 0):g} lb/ft³ × depth"
            lines.append(desc)
        return result, lines

    def on_run(self):
        self.canvas.clear()
        self.canvas.refresh()
        super().on_run()

    def draw(self, ax, v, ctx):
        draw_lateral_pile(ax, ctx)
