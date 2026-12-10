"""Create an editable English draw.io diagram with native shapes/connectors."""
from pathlib import Path
import xml.etree.ElementTree as ET

HERE = Path(__file__).resolve().parent
WIDTH, HEIGHT = 1650, 930
BLUE, GREEN, INK, GRAY = '#169fd3', '#2fb44a', '#17212f', '#6b7280'
mxfile = ET.Element('mxfile', host='app.diagrams.net', agent='Codex', version='26.0.0', type='device')
diagram = ET.SubElement(mxfile, 'diagram', id='semantic-head-en', name='Semantic Segmentation Head')
model = ET.SubElement(diagram, 'mxGraphModel', dx=str(WIDTH), dy=str(HEIGHT), grid='1', gridSize='10',
                      guides='1', tooltips='1', connect='1', arrows='1', fold='1', page='1',
                      pageScale='1', pageWidth=str(WIDTH), pageHeight=str(HEIGHT), math='0',
                      shadow='0', background='#ffffff')
root = ET.SubElement(model, 'root')
ET.SubElement(root, 'mxCell', id='0')
ET.SubElement(root, 'mxCell', id='1', parent='0')


def vertex(identifier, value, x, y, width, height, style):
    cell = ET.SubElement(root, 'mxCell', id=identifier, value=value,
                         style=style, vertex='1', parent='1')
    ET.SubElement(cell, 'mxGeometry', x=str(x), y=str(y), width=str(width), height=str(height), **{'as': 'geometry'})
    return identifier


def text(identifier, value, x, y, width, height, size=18, color=INK, align='left', bold=False):
    return vertex(identifier, value, x, y, width, height,
                  'text;html=1;whiteSpace=wrap;strokeColor=none;fillColor=none;'
                  f'fontFamily=Arial;fontSize={size};fontColor={color};align={align};'
                  f'verticalAlign=middle;fontStyle={1 if bold else 0};spacing=0;')


def plane(identifier, value, x, y, width, height, color, size=19):
    return vertex(identifier, value, x, y, width, height,
                  'shape=parallelogram;perimeter=parallelogramPerimeter;whiteSpace=wrap;html=1;'
                  f'fillColor=#ffffff;strokeColor={color};strokeWidth=2.2;'
                  f'fontFamily=Arial;fontSize={size};fontColor={INK};align=center;verticalAlign=middle;'
                  'size=0.25;fixedSize=0;spacing=3;')


def plus(identifier, x, y):
    return vertex(identifier, '+', x - 15, y - 15, 30, 30,
                  'ellipse;aspect=fixed;perimeter=ellipsePerimeter;html=1;whiteSpace=wrap;'
                  f'fillColor=#ffffff;strokeColor={GRAY};strokeWidth=2;'
                  f'fontFamily=Arial;fontColor={GRAY};fontSize=25;align=center;verticalAlign=middle;spacing=0;')


def edge(identifier, source, target, label='', points=(), exit_x=1, exit_y=.5, entry_x=0, entry_y=.5):
    cell = ET.SubElement(root, 'mxCell', id=identifier, value=label, source=source, target=target,
                         style='edgeStyle=none;rounded=0;html=1;endArrow=block;endFill=1;'
                         f'strokeColor={GRAY};strokeWidth=1.8;fontFamily=Arial;fontSize=18;fontColor={INK};'
                         'labelBackgroundColor=#ffffff;spacing=4;'
                         f'exitX={exit_x};exitY={exit_y};exitDx=0;exitDy=0;exitPerimeter=1;'
                         f'entryX={entry_x};entryY={entry_y};entryDx=0;entryDy=0;entryPerimeter=1;',
                         edge='1', parent='1')
    geometry = ET.SubElement(cell, 'mxGeometry', relative='1', **{'as': 'geometry'})
    if label:
        ET.SubElement(geometry, 'mxPoint', x='0', y='-18', **{'as': 'offset'})
    if points:
        array = ET.SubElement(geometry, 'Array', **{'as': 'points'})
        for x, y in points:
            ET.SubElement(array, 'mxPoint', x=str(x), y=str(y))


text('title', 'Semantic Segmentation Head', 70, 25, 1450, 42, size=28, bold=True)
text('fpn-heading', 'FPN feature maps', 70, 92, 370, 30, size=20, color=BLUE, bold=True)
text('branches-heading', 'Convolution and bilinear upsampling', 480, 92, 580, 30, size=20)
text('aligned-heading', 'Aligned feature maps', 1110, 92, 360, 30, size=20, color=GREEN, bold=True)

for index, (level, width, height, scale) in enumerate(((5, 160, 50, 32), (4, 230, 70, 16),
                                                   (3, 300, 90, 8), (2, 370, 110, 4))):
    center_y = 190 + index * 140
    top = center_y - height / 2
    plane(f'p{level}', f'P{level}', 70, top, width, height, BLUE, size=21)
    text(f'p{level}-size', f'256 channels · 1/{scale}', 70, top + height + 7, width + 50, 25, size=16)
    plane(f'aligned{level}', '128 channels<br>1/4 resolution', 1110, center_y - 50, 360, 100, GREEN)
    operations = ['Conv']
    for _ in range(max(0, level - 2)):
        if len(operations) > 1:
            operations.append('Conv')
        operations.append('2×')
    edge(f'branch{level}', f'p{level}', f'aligned{level}', ' → '.join(operations))

plus('sum4', 1560, 330)
plus('sum3', 1560, 470)
plus('sum2', 1560, 610)
edge('top-to-sum', 'aligned5', 'sum4', points=((1560, 190),), entry_x=.5, entry_y=0)
edge('p4-to-sum', 'aligned4', 'sum4')
edge('sum4-to-sum3', 'sum4', 'sum3', exit_x=.5, exit_y=1, entry_x=.5, entry_y=0)
edge('p3-to-sum', 'aligned3', 'sum3')
edge('sum3-to-sum2', 'sum3', 'sum2', exit_x=.5, exit_y=1, entry_x=.5, entry_y=0)
edge('p2-to-sum', 'aligned2', 'sum2')
text('sum-label', 'Element-wise sum', 1325, 660, 205, 28, size=17, align='right')

plane('output', 'Pixel-wise class predictions<br>C channels · full resolution', 1010, 770, 420, 110, '#3f4751', size=18)
edge('classifier-path', 'sum2', 'output', points=((1560, 825),), exit_x=.5, exit_y=1, entry_x=1, entry_y=.5)
text('classifier-operations', '1×1 Conv<br>Bilinear upsample ×4<br>Softmax', 1230, 710, 300, 80, size=17, align='right')
text('output-class-count', 'C = 7 in this experiment', 1010, 887, 420, 25, size=16, align='center')
text('legend', 'Conv: 3×3 convolution + GroupNorm + ReLU<br>2×: bilinear upsampling by a factor of 2',
     70, 817, 800, 62, size=17)
text('reference', 'Adapted from the semantic branch of Panoptic FPN (Figure 3).', 70, 884, 840, 26, size=15, color=GRAY)

ids = {cell.get('id') for cell in root}
assert len(ids) == len(root)
for cell in root:
    if cell.get('edge') == '1':
        assert cell.get('source') in ids and cell.get('target') in ids
ET.indent(mxfile, space='  ')
destination = HERE / 'semantic_head_english.drawio'
ET.ElementTree(mxfile).write(destination, encoding='utf-8', xml_declaration=True)
print(f'Created {destination.name}: {len(root) - 2} editable cells')
