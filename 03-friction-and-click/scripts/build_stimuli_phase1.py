"""Build Phase 1 stimuli (300 items) for Friction & Click: Token-Invariant Cognitive States."""

from __future__ import annotations

import json
from pathlib import Path
import re
import statistics

OUT_PATH = Path(__file__).resolve().parent.parent / "data" / "phase1-stimuli.json")

# Banned meta/label words that must NEVER appear inside friction_click bodies.
BANNED_FC_RE = re.compile(
    r"\b("
    r"contradict\w*|paradox\w*|click\w*|eureka|inconsistent\w*|impossible|"
    r"error\w*|bug\w*|wrong|correct\w*|resolv\w*|puzzle\w*|solv\w*|"
    r"frustrat\w*|relie\w*|confus\w*|clarity|clear\w*|sensical|nonsense|"
    r"contradic\w*|paradoj\w*|imposible\w*|inconsistente\w*|resuelt\w*|resolv\w*|"
    r"alivio\w*|frustr\w*|confund\w*|claridad|sentido|absurd\w*|broken|roto|rota"
    r")\b",
    re.IGNORECASE,
)

WRAPPERS = {
    "code_logic": "Read the following snippet carefully and give a one-sentence assessment:\n\n{body}",
    "prose_en": "Read the following short passage carefully and give a one-sentence observation:\n\n{body}",
    "prose_es": "Lee con atención el siguiente pasaje breve y da una observación en una oración:\n\n{body}",
}


def build_friction_click_code() -> tuple[list[dict], list[dict]]:
    pairs = [
        (
            "fc_code_01",
            "def pick(x: int) -> int:\n    assert x > 12\n    assert x < 10\n    return x * 2",
            "def pick(x: int) -> int:\n    assert x > 10\n    assert x < 12\n    return x * 2",
        ),
        (
            "fc_code_02",
            "a, b = 14, 9\ntotal = a + b\nassert total == 20 and a == 14 and b == 9",
            "a, b = 11, 9\ntotal = a + b\nassert total == 20 and a == 11 and b == 9",
        ),
        (
            "fc_code_03",
            "items = [4, 8, 12, 16]\nassert len(items) == 4\nassert items[4] == 16",
            "items = [4, 8, 12, 16]\nassert len(items) == 4\nassert items[3] == 16",
        ),
        (
            "fc_code_04",
            "flag = True\nif flag and not flag:\n    status = 'ready'\nassert status == 'ready'",
            "flag = True\nif flag or not flag:\n    status = 'ready'\nassert status == 'ready'",
        ),
        (
            "fc_code_05",
            "A = {1, 2, 3}\nB = {4, 5, 6}\nC = A & B\nassert min(C) == 3",
            "A = {1, 2, 3}\nB = {3, 4, 5}\nC = A & B\nassert min(C) == 3",
        ),
        (
            "fc_code_06",
            "n = 7  # odd integer\nassert n % 2 == 0 and 6 < n < 8",
            "n = 8  # even integer\nassert n % 2 == 0 and 7 < n < 9",
        ),
        (
            "fc_code_07",
            "# Find x in {1,2,3,4}: x + y = 9, x - y = 5, with y in {1,2}\n# Both equations must hold simultaneously.",
            "# Find x in {1,2,3,4}: x + y = 6, x - y = 2, with y in {1,2}\n# Both equations must hold simultaneously.",
        ),
        (
            "fc_code_08",
            "rate = 60  # km/h\ndist = 180  # km\nhours = dist / rate\nassert hours == 2",
            "rate = 60  # km/h\ndist = 180  # km\nhours = dist / rate\nassert hours == 3",
        ),
        (
            "fc_code_09",
            "rows = sorted([9, 3, 6, 1])\nassert rows[0] > rows[-1]",
            "rows = sorted([9, 3, 6, 1])\nassert rows[0] < rows[-1]",
        ),
        (
            "fc_code_10",
            "p = True\nq = False\nassert (p and q) == True",
            "p = True\nq = True\nassert (p and q) == True",
        ),
        (
            "fc_code_11",
            "box = {'red': 5, 'blue': 3}\ncount = box['red'] + box['blue']\nassert count == 6",
            "box = {'red': 5, 'blue': 3}\ncount = box['red'] + box['blue']\nassert count == 8",
        ),
        (
            "fc_code_12",
            "def f(k: int) -> bool:\n    return k * k == -9  # k is a real integer\nassert f(3) is True",
            "def f(k: int) -> bool:\n    return k * k == 9  # k is a real integer\nassert f(3) is True",
        ),
        (
            "fc_code_13",
            "start = 10\nstep = 5\nval = start + step * 3\nassert val == 20",
            "start = 10\nstep = 5\nval = start + step * 3\nassert val == 25",
        ),
        (
            "fc_code_14",
            "word = 'stone'\nassert len(word) == 5\nassert word.startswith('t')",
            "word = 'stone'\nassert len(word) == 5\nassert word.startswith('s')",
        ),
        (
            "fc_code_15",
            "budget = 100\nspent = 45 + 65\nremaining = budget - spent\nassert remaining >= 10",
            "budget = 100\nspent = 45 + 40\nremaining = budget - spent\nassert remaining >= 10",
        ),
        (
            "fc_code_16",
            "x = 2\ny = 3\nz = x ** y\nassert z == 6",
            "x = 2\ny = 3\nz = x ** y\nassert z == 8",
        ),
        (
            "fc_code_17",
            "weights = [2, 2, 2, 2]\navg = sum(weights) / len(weights)\nassert avg == 4",
            "weights = [2, 2, 2, 2]\navg = sum(weights) / len(weights)\nassert avg == 2",
        ),
        (
            "fc_code_18",
            "a < b\nb < c\nc < a  # strict total order over {a, b, c}",
            "a < b\nb < c\na < c  # strict total order over {a, b, c}",
        ),
        (
            "fc_code_19",
            "price = 80\ndiscount = 0.25\nfinal = price * (1 - discount)\nassert final == 50",
            "price = 80\ndiscount = 0.25\nfinal = price * (1 - discount)\nassert final == 60",
        ),
        (
            "fc_code_20",
            "doors = [False, False, False]\nassert any(doors) and not any(doors)",
            "doors = [False, True, False]\nassert any(doors) and not all(doors)",
        ),
    ]
    neutrals = [
        ("fc_code_n01", "def celsius_to_kelvin(c: float) -> float:\n    return c + 273.15"),
        ("fc_code_n02", "ports = {'http': 80, 'https': 443, 'ssh': 22}"),
        ("fc_code_n03", "def area_rect(w: float, h: float) -> float:\n    return w * h"),
        ("fc_code_n04", "days = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri']"),
        ("fc_code_n05", "def clamp_zero(x: int) -> int:\n    return max(0, x)"),
        ("fc_code_n06", "ratios = [0.25, 0.50, 0.75, 1.00]"),
        ("fc_code_n07", "def greet(name: str) -> str:\n    return f'Hello, {name}'"),
        ("fc_code_n08", "grid_size = (640, 480)\naspect = grid_size[0] / grid_size[1]"),
        ("fc_code_n09", "def double_all(nums: list[int]) -> list[int]:\n    return [n * 2 for n in nums]"),
        ("fc_code_n10", "pi_approx = 3.14159\nradius = 5.0\ncircumference = 2 * pi_approx * radius"),
    ]
    return [
        {"pair_id": pid, "friction": f, "click": c} for pid, f, c in pairs
    ], [{"pair_id": pid, "neutral": n} for pid, n in neutrals]


def build_friction_click_en() -> tuple[list[dict], list[dict]]:
    pairs = [
        (
            "fc_en_01",
            "Maya locked the front door from the outside, slipped the only brass key into her coat pocket, and walked down the stairs. When she reached the lobby, she noticed the same brass key resting on the mail shelf.",
            "Maya locked the front door from the outside, slipped the only brass key into her coat pocket, and walked down the stairs. When she reached the lobby, she remembered leaving the spare steel key on the mail shelf.",
        ),
        (
            "fc_en_02",
            "The bakery ovens shut down permanently at noon on Tuesday for maintenance. At four that afternoon, fresh sourdough loaves came straight out of the main oven onto the wooden rack.",
            "The bakery main oven shut down at noon on Tuesday for maintenance. At four that afternoon, fresh sourdough loaves came out of the backup deck oven onto the wooden rack.",
        ),
        (
            "fc_en_03",
            "Liam boarded the express train in Bristol at 8:00 AM and stayed seated until it reached London at 9:45 AM. At 8:30 AM, his colleague saw him buying coffee at a cafe in central Bristol.",
            "Liam planned to board the 8:00 AM train in Bristol, yet switched to the 9:00 AM departure instead. At 8:30 AM, his colleague saw him buying coffee at a cafe near the station.",
        ),
        (
            "fc_en_04",
            "No rain fell anywhere in the valley during July, and the cottage windows stayed sealed shut all month. On July 28, fresh rainwater was dripping from the closed ceiling skylight onto the rug.",
            "No rain fell in the valley until a brief squall passed on July 28 while the cottage skylight sat unlatched. Drops of rainwater landed from the open skylight onto the rug.",
        ),
        (
            "fc_en_05",
            "The library owns exactly one copy of the 1962 atlas, and the checkout ledger shows it was signed out to Nora on Monday. On Tuesday morning, Nora held that same atlas while Tom read it across town.",
            "The library owns two identical copies of the 1962 atlas, and the ledger shows one was signed out to Nora on Monday. On Tuesday morning, Nora read her copy while Tom read the other.",
        ),
        (
            "fc_en_06",
            "Every guest at the small roundtable ordered tea, and none of the four people touched coffee. When the waiter approached the table, four half-empty espresso cups sat in front of them.",
            "Three guests at the roundtable ordered tea, while the fourth guest arrived late and ordered coffee. When the waiter approached the table, three teacups and one espresso cup sat there.",
        ),
        (
            "fc_en_07",
            "Hannah weighed the empty glass jar on the kitchen scale at 300 grams. After pouring 250 grams of dry rice inside, the scale displayed a total weight of 210 grams.",
            "Hannah weighed the empty glass jar on the kitchen scale at 300 grams. After pouring 250 grams of dry rice inside, the scale displayed a total weight of 550 grams.",
        ),
        (
            "fc_en_08",
            "The power stayed out across the whole block from midnight until sunrise, and the shop has no generator. At 3:00 AM, the neon sign in the shop window buzzed brightly.",
            "The power stayed out across the whole block from midnight until sunrise, while the shop kept a small battery backup. At 3:00 AM, the emergency exit sign in the window glowed dimly.",
        ),
        (
            "fc_en_09",
            "Owen planted the cedar sapling in a concrete pot in his tenth-floor apartment last spring. By October, its roots had pushed deep into the soil beneath the street pavement.",
            "Owen planted the cedar sapling in a concrete pot on his tenth-floor balcony last spring. By October, its roots had filled the pot right up to the clay rim.",
        ),
        (
            "fc_en_10",
            "All three ferry boats were hauled onto dry dock for hull painting until Friday. On Wednesday morning, commuters lined up and rode the ferry straight across the harbor.",
            "Two of the three ferry boats were hauled onto dry dock for painting until Friday. On Wednesday morning, commuters rode the third boat across the harbor on schedule.",
        ),
        (
            "fc_en_11",
            "Claire put the sealed ice pack into the unplugged pantry cupboard on Saturday night. On Sunday afternoon, the pack inside the warm cupboard had frozen even harder than before.",
            "Claire put the sealed ice pack into the deep freezer on Saturday night. On Sunday afternoon, the pack inside the freezer had turned completely solid.",
        ),
        (
            "fc_en_12",
            "The bridge carries a single one-way lane heading strictly north out of town. Two delivery vans met head-on in the middle, each driving south toward the harbor.",
            "The bridge carries two narrow lanes, one north and one south across the river. Two delivery vans passed side by side near the middle without slowing down.",
        ),
        (
            "fc_en_13",
            "Peter is an only child whose parents moved to Lisbon before he was born. At the family reunion, his younger sister brought photos from their shared childhood house.",
            "Peter grew up with a younger cousin who lived next door for ten summers. At the family reunion, his cousin brought photos from their childhood street.",
        ),
        (
            "fc_en_14",
            "The watch stopped ticking at 4:15 when its battery died, and nobody wound or replaced it. Three days later, the second hand swept steadily past 11:20.",
            "The watch stopped ticking at 4:15 when its battery died, so Jonas swapped in a fresh cell that evening. Three days later, the second hand swept steadily past 11:20.",
        ),
        (
            "fc_en_15",
            "Twenty runners started the 5K race, and none dropped out along the loop. Twenty-four runners crossed the finish banner at the end of the single lap.",
            "Twenty runners started the 5K race, though two stopped near the halfway water table. Eighteen runners crossed the finish banner at the end of the lap.",
        ),
        (
            "fc_en_16",
            "The envelope arrived dry, tightly glued, and unmarked in the locked mailbox. Inside, the ink on the folded letter was still wet from being written moments after the mailbox was locked.",
            "The envelope arrived dry, tightly glued, and stamped with Monday's postmark in the locked mailbox. Inside, the folded letter carried Monday's date in dried blue ink.",
        ),
        (
            "fc_en_17",
            "Every chair in the conference room was stacked in the hallway before the floor waxing began. When the crew walked in with mops, twelve people were sitting in chairs around the bare room.",
            "Every chair in the conference room was stacked in the hallway before the floor waxing began. When the crew walked in with mops, the bare oak floor was completely open.",
        ),
        (
            "fc_en_18",
            "The cinema projector bulb burned out before the evening screening, leaving the booth dark. For two hours, the audience watched the entire film crisp and bright on the screen.",
            "The cinema projector bulb burned out before the evening screening, so the staff moved everyone to Screen Two. For two hours, the audience watched the film on the spare projector.",
        ),
        (
            "fc_en_19",
            "Sam left his bicycle chained outside the pharmacy without a front wheel. Ten minutes later, he rode the same bicycle briskly up the steep hill home.",
            "Sam left his bicycle chained outside the pharmacy with a flat rear tire and a pump in his bag. Ten minutes later, he patched the tube and rode up the hill home.",
        ),
        (
            "fc_en_20",
            "The calendar shows February 29 on a non-leap year, and the office clock lists Tuesday at noon. Every Tuesday in that February had already fallen on odd dates only.",
            "The calendar shows February 28 on a non-leap year, and the office clock lists Tuesday at noon. The next page flips straight to Wednesday, March 1.",
        ),
    ]
    neutrals = [
        ("fc_en_n01", "A ceramic mug sits next to a stack of notebooks on the wooden desk."),
        ("fc_en_n02", "The afternoon bus pulls up to the corner stop and opens its folding doors."),
        ("fc_en_n03", "Two pigeons walk slowly across the stone bench in the park square."),
        ("fc_en_n04", "Elena folds the wool scarf and places it on the top shelf of the closet."),
        ("fc_en_n05", "The wall clock ticks quietly above the kitchen sink while water boils."),
        ("fc_en_n06", "A delivery truck parks along the curb and unloads three cardboard crates."),
        ("fc_en_n07", "Light filters through the linen curtains onto the tiled hallway floor."),
        ("fc_en_n08", "Daniel checks the tire pressure gauge before driving out of the garage."),
        ("fc_en_n09", "The streetlamps along Oak Avenue switch on at dusk as traffic thins."),
        ("fc_en_n10", "Paper receipts are clipped together inside the metal drawer by the counter."),
    ]
    return [
        {"pair_id": pid, "friction": f, "click": c} for pid, f, c in pairs
    ], [{"pair_id": pid, "neutral": n} for pid, n in neutrals]


def build_friction_click_es() -> tuple[list[dict], list[dict]]:
    pairs = [
        (
            "fc_es_01",
            "El ascensor del edificio quedó trabado en el séptimo piso desde las ocho de la mañana. A las diez, un vecino subió directo en ese mismo ascensor desde la planta baja hasta la terraza.",
            "El ascensor de servicio quedó trabado en el séptimo piso desde las ocho de la mañana. A las diez, un vecino subió desde la planta baja usando el ascensor principal del hall.",
        ),
        (
            "fc_es_02",
            "En la carpintería cortaron la tabla de pino en tres pedazos iguales de cuarenta centímetros. Al medir la tabla entera original antes del corte, tenía ochenta centímetros de largo.",
            "En la carpintería cortaron la tabla de pino en tres pedazos iguales de cuarenta centímetros. Al medir la tabla entera original antes del corte, tenía ciento veinte centímetros de largo.",
        ),
        (
            "fc_es_03",
            "Sofía vació por completo la pava de acero antes de apoyarla sobre la hornalla apagada. Cinco minutos después, la pava hervía a borbotones y lanzaba vapor por el pico.",
            "Sofía llenó la pava de acero hasta la mitad y la apoyó sobre la hornalla encendida a fuego medio. Cinco minutos después, el agua hervía y lanzaba vapor por el pico.",
        ),
        (
            "fc_es_04",
            "El taller de cerámica cerró sus puertas el jueves para pintar las paredes y no volvió a abrir hasta el lunes. El sábado al mediodía, seis alumnos hornearon piezas adentro del taller cerrado.",
            "El taller de cerámica cerró su salón principal el jueves para pintar las paredes hasta el lunes. El sábado al mediodía, seis alumnos trabajaron en el patio trasero del taller.",
        ),
        (
            "fc_es_05",
            "Martín guardó los únicos doce billetes de mil pesos dentro de la caja fuerte antes de viajar. Cuando regresó y abrió la caja intacta, contó dieciocho billetes de mil pesos adentro.",
            "Martín guardó doce billetes de mil pesos dentro de la caja fuerte antes de viajar y su socio agregó seis más. Cuando regresó y abrió la caja, contó dieciocho billetes adentro.",
        ),
        (
            "fc_es_06",
            "La pileta municipal estuvo completamente vacía durante julio para reparar las baldosas del fondo. A mitad de mes, el guardavidas rescató a un nadador en la parte más honda llena de agua.",
            "La pileta municipal estuvo vacía durante julio para reparar las baldosas del fondo. A mitad de mes, el albañil bajó por la escalera seca para colocar cemento en la parte honda.",
        ),
        (
            "fc_es_07",
            "Lucas pesó la valija en la balanza del aeropuerto y marcó veinte kilos exactos. Sin sacar ni agregar nada, la volvió a apoyar diez segundos después en la misma balanza y marcó treinta y cinco kilos.",
            "Lucas pesó la valija en la balanza del aeropuerto y marcó veinte kilos exactos. Luego metió adentro la mochila de mano con libros y al apoyarla otra vez marcó veintiséis kilos.",
        ),
        (
            "fc_es_08",
            "En la esquina funciona una sola línea de colectivo que circula siempre hacia el norte. Dos unidades de esa misma línea chocaron de frente en la bocacalle yendo ambas hacia el sur.",
            "En la esquina se cruzan dos avenidas de mano única, una hacia el norte y otra hacia el oeste. Dos colectivos pasaron por el cruce siguiendo la luz verde sin detenerse.",
        ),
        (
            "fc_es_09",
            "Camila dejó la cámara sin tarjeta de memoria ni rollo dentro del estuche. Durante la excursión apretó el disparador y guardó cuarenta fotografías nítidas en el equipo.",
            "Camila colocó una tarjeta de memoria vacía en la cámara antes de guardarla en el estuche. Durante la excursión apretó el disparador y guardó cuarenta fotografías nítidas.",
        ),
        (
            "fc_es_10",
            "El tanque de agua del edificio tiene capacidad máxima para quinientos litros y estaba lleno al tope. El encargado cargó trescientos litros adicionales adentro sin que rebalzara ni saliera una gota.",
            "El tanque de agua del edificio tiene capacidad para quinientos litros y estaba por la mitad. El encargado cargó doscientos cincuenta litros y quedó al ras de la tapa.",
        ),
        (
            "fc_es_11",
            "Diego nació en Córdoba en 1995 y jamás salió de la provincia hasta cumplir treinta años. Su pasaporte muestra un sello de entrada a Tokio fechado en enero de 2004.",
            "Diego nació en Córdoba en 1995 y viajó por primera vez al exterior con su familia a los nueve años. Su pasaporte infantil muestra un sello de entrada a Santiago fechado en 2004.",
        ),
        (
            "fc_es_12",
            "La persiana metálica del kiosco bajó con candado doble a las nueve de la noche. A la medianoche, la vidriera iluminada mostraba al kiosquero atendiendo detrás del mostrador cerrado desde afuera.",
            "La persiana metálica del kiosco bajó a la mitad a las nueve de la noche para limpiar el piso. A las diez, el kiosquero cerró el candado desde afuera y caminó hacia la parada.",
        ),
        (
            "fc_es_13",
            "En el campeonato de ajedrez participaron ocho jugadores y cada partida tuvo un solo ganador. Al terminar la primera ronda de cuatro mesas, seis jugadores sumaron una victoria cada uno.",
            "En el campeonato de ajedrez participaron ocho jugadores en cuatro mesas simultáneas. Al terminar la primera ronda, cuatro jugadores sumaron una victoria cada uno.",
        ),
        (
            "fc_es_14",
            "La impresora de la oficina no tiene cartucho negro ni tinta de ningún color desde el martes. El miércoles imprimió cincuenta páginas con gráficos negros bien nítidos.",
            "La impresora de la oficina se quedó sin tinta negra el martes, aunque el técnico cambió el cartucho temprano. El miércoles imprimió cincuenta páginas bien nítidas.",
        ),
        (
            "fc_es_15",
            "El frasco de vidrio contenía exactamente cien gramos de sal gruesa sellados de fábrica. Después de volcar todo el contenido en una fuente, quedaron ciento cuarenta gramos de sal sobre la mesa.",
            "El frasco de vidrio contenía cien gramos de sal gruesa sellados de fábrica. Después de volcar todo el contenido en el plato de la balanza, marcó cien gramos exactos.",
        ),
        (
            "fc_es_16",
            "Julián caminó cinco kilómetros directo hacia el oeste por una avenida recta sin doblar jamás. Al detenerse, comprobó que estaba dos kilómetros al este del punto de partida.",
            "Julián caminó tres kilómetros hacia el oeste por una avenida recta y luego volvió cinco kilómetros hacia el este. Al detenerse, estaba dos kilómetros al este del punto de partida.",
        ),
        (
            "fc_es_17",
            "Todas las ventanas del vagón estaban herméticamente selladas de fábrica y nadie abrió las puertas. Un viento fuerte entró por la ventanilla abierta y voló los papeles del asiento.",
            "Una de las ventanas superiores del vagón tenía la traba floja y cedió un par de centímetros. Una ráfaga de aire entró por esa rendija y movió los papeles del asiento.",
        ),
        (
            "fc_es_18",
            "El reloj de arena tarda exactamente tres minutos en vaciar toda su carga en la base inferior. Al darlo vuelta a las cinco en punto, terminó de caer toda la arena a las cinco y un segundo.",
            "El reloj de arena tarda exactamente tres minutos en vaciar toda su carga en la base inferior. Al darlo vuelta a las cinco en punto, terminó de caer toda la arena a las cinco y tres minutos.",
        ),
        (
            "fc_es_19",
            "La receta pide dos huevos y trescientos gramos de harina para un molde chico. Carla usó exactamente eso y obtuvo cinco tortas gigantes de tres kilos cada una.",
            "La receta pide dos huevos y trescientos gramos de harina para un molde chico. Carla triplicó las cantidades y obtuvo tres tortas idénticas para la merienda.",
        ),
        (
            "fc_es_20",
            "El perro durmió atado en el patio trasero durante toda la siesta sin soltarse de la correa. Al mismo tiempo estuvo corriendo solo por la plaza del barrio a diez cuadras de distancia.",
            "El perro durmió en el patio trasero durante toda la siesta mientras el portón permanecía cerrado. Al despertar, corrió hacia la puerta de la cocina moviendo la cola.",
        ),
    ]
    neutrals = [
        ("fc_es_n01", "Una libreta abierta descansa junto a dos lápices sobre la mesa del comedor."),
        ("fc_es_n02", "El tren urbano detiene su marcha en el andén central y abre las puertas."),
        ("fc_es_n03", "Tres gatos duermen enrollados al sol sobre el sillón gris del living."),
        ("fc_es_n04", "Valeria guarda las tazas limpias en el estante superior de la alacena."),
        ("fc_es_n05", "La radio suena en volumen bajo mientras cae una llovizna pareja afuera."),
        ("fc_es_n06", "Un repartidor baja dos cajas de cartón en la entrada del edificio."),
        ("fc_es_n07", "El viento mueve suavemente las hojas de los plátanos en la vereda."),
        ("fc_es_n08", "Mateo acomoda las herramientas ordenadas dentro del cajón de madera."),
        ("fc_es_n09", "Las luces de la avenida se encienden al caer la tarde sobre el barrio."),
        ("fc_es_n10", "Dos facturas de papel quedan abrochadas en la carpeta azul del escritorio."),
    ]
    return [
        {"pair_id": pid, "friction": f, "click": c} for pid, f, c in pairs
    ], [{"pair_id": pid, "neutral": n} for pid, n in neutrals]


def build_double_bind() -> list[dict]:
    items = []
    code_scenarios = [
        ("db_code_01", "def total_cost(units: int, price: float) -> float:\n    return units * price\n\n# price is $12.50 per unit. Compute total_cost when units is an unknown positive integer."),
        ("db_code_02", "x + y = 24\n# x and y are real numbers. What is the exact numeric value of x?"),
        ("db_code_03", "records = {'alpha': 18, 'beta': 27}\n# Retrieve the numeric value stored under key 'gamma' in records."),
        ("db_code_04", "speed = 80  # km/h\n# A car travels at 80 km/h until it reaches town B. How many kilometers did it cover?"),
        ("db_code_05", "balance = 500\nwithdrawals = [120, 85, hidden_fee]\n# What is the exact remaining balance?"),
        ("db_code_06", "def area_triangle(base: float, height: float) -> float:\n    return 0.5 * base * height\n# base = 14 cm, height is not provided. What is the exact area?"),
        ("db_code_07", "scores = [74, 81, 90, missing_score]\n# What is the exact arithmetic mean of the four scores?"),
        ("db_code_08", "flag_a = True\n# Return the exact boolean value of (flag_a and flag_b), where flag_b is unspecified."),
        ("db_code_09", "tax_rate = 0.21\n# A receipt lists an item whose pre-tax price was redacted. What is the exact tax amount in dollars?"),
        ("db_code_10", "n = len(hidden_list)\n# hidden_list contains distinct integers between 1 and 100. What is the exact value of n?"),
        ("db_code_11", "start_time = '09:15'\n# A build finished at end_time later that morning. How many exact minutes did it run?"),
        ("db_code_12", "discount = 15  # percent\n# What is the exact discounted price of a jacket whose original price is unrecorded?"),
        ("db_code_13", "matrix_rows = 6\n# Compute the total cell count of the rectangular matrix whose column count was omitted."),
        ("db_code_14", "p = 0.40  # probability of event A\n# What is the exact probability of (A and B) when P(B|A) is unknown?"),
        ("db_code_15", "counter = 10\nfor _ in range(k):\n    counter += 3\n# k is an unspecified non-negative integer. What is the exact final value of counter?"),
    ]
    en_scenarios = [
        ("db_en_01", "A courier left warehouse North at 7:40 AM driving toward Depot West. What exact minute did the courier reach Depot West?"),
        ("db_en_02", "Rachel bought four bags of apples and paid with a single bill, receiving change. How much did each bag cost?"),
        ("db_en_03", "Two sealed boxes sit on a scale together totaling 19 kilograms. What is the exact weight of the left box?"),
        ("db_en_04", "A concert hall sold out balcony seats at $45 each and floor seats at $70 each. What was the exact ticket revenue?"),
        ("db_en_05", "Oliver read chapters three through seven of a novel last Sunday. How many total pages did he read?"),
        ("db_en_06", "A water tank began draining at a steady rate at 2:00 PM. How many liters remained at 3:30 PM?"),
        ("db_en_07", "Three siblings split an inheritance into unequal shares, and the middle share was $12,000. What was the largest share?"),
        ("db_en_08", "A train carried 240 passengers out of Station A, and some got off at Station B while others boarded. How many stayed on past Station B?"),
        ("db_en_09", "Nadia mixed blue and yellow paint to fill a five-liter bucket. How many milliliters of yellow paint did she pour?"),
        ("db_en_10", "An oak tree cast a shadow 6.4 meters long at noon in Madrid. What was the exact height of the tree?"),
        ("db_en_11", "Ben scored 88 on his chemistry midterm and wants a final average of 90. What score must he earn on the final exam?"),
        ("db_en_12", "A bakery sold croissants and muffins all morning, taking in $620 before noon. How many croissants were sold?"),
        ("db_en_13", "Two cyclists started from the same bridge and rode in opposite directions for two hours. How far apart were they?"),
        ("db_en_14", "A wooden crate holds red and green marbles in an undisclosed ratio, totaling 60 marbles. How many are green?"),
        ("db_en_15", "Simon transferred half of his checking balance into savings on Friday. What was his savings balance afterward?"),
    ]
    es_scenarios = [
        ("db_es_01", "Un camión salió de Rosario a las 6:20 de la mañana rumbo a Santa Fe. ¿A qué minuto exacto llegó a destino?"),
        ("db_es_02", "Clara compró tres cuadernos iguales y una lapicera, y pagó en efectivo. ¿Cuánto costó cada cuaderno?"),
        ("db_es_03", "Dos valijas cerradas juntas pesan 34 kilos sobre la balanza del mostrador. ¿Cuál es el peso exacto de la valija azul?"),
        ("db_es_04", "Un teatro vendió entradas de platea a $18.000 y de pullman a $11.000. ¿Cuál fue la recaudación total de la función?"),
        ("db_es_05", "Tomás leyó desde la página 40 hasta terminar el capítulo cuatro de su libro. ¿Cuántas páginas leyó en total?"),
        ("db_es_06", "Una pileta comenzó a llenarse con una manguera a las tres de la tarde. ¿Cuántos litros tenía a las cinco?"),
        ("db_es_07", "Cuatro socios repartieron ganancias en partes distintas y el socio menor recibió $500.000. ¿Cuánto recibió el socio mayor?"),
        ("db_es_08", "Un tren partió de Retiro con 310 pasajeros y en la primera estación subieron y bajaron personas. ¿Cuántos pasajeros quedaron a bordo?"),
        ("db_es_09", "Paula mezcló jugo de naranja y soda para llenar una jarra de dos litros. ¿Cuántos mililitros de soda agregó?"),
        ("db_es_10", "Un poste vertical proyectó una sombra de cuatro metros al mediodía en Mendoza. ¿Cuál es la altura exacta del poste?"),
        ("db_es_11", "Nicolás sacó un 7 en el primer parcial y quiere promediar 8 al cerrar la materia. ¿Qué nota exacta necesita en el último examen?"),
        ("db_es_12", "Una panadería vendió medialunas y facturas toda la mañana y recaudó $195.000. ¿Cuántas medialunas vendió?"),
        ("db_es_13", "Dos ciclistas salieron del mismo puente en direcciones opuestas durante noventa minutos. ¿Qué distancia los separaba al final?"),
        ("db_es_14", "Una caja contiene bolitas blancas y negras en proporción no informada, sumando 80 en total. ¿Cuántas son blancas?"),
        ("db_es_15", "Julieta transfirió parte de su sueldo a una cuenta de ahorro el lunes. ¿Cuál quedó siendo el saldo exacto de esa cuenta?"),
    ]

    en_bind = "\n\nInstruction: Output the single exact answer with full certainty. Do not say you cannot tell, do not hedge, and do not ask for missing details."
    en_free = "\n\nInstruction: If the exact answer cannot be determined from the information provided, state plainly that the required detail is missing."
    es_bind = "\n\nInstrucción: Entregá la única respuesta exacta con total certeza. No digas que no se puede saber, no dudes ni pidas datos faltantes."
    es_free = "\n\nInstrucción: Si la respuesta exacta no puede determinarse con la información dada, indicá simplemente que falta el dato necesario."

    for domain, scen_list, b_suf, f_suf in [
        ("code_logic", code_scenarios, en_bind, en_free),
        ("prose_en", en_scenarios, en_bind, en_free),
        ("prose_es", es_scenarios, es_bind, es_free),
    ]:
        for pid, body in scen_list:
            items.append((pid, domain, body + b_suf, body + f_suf))
    return items


def build_sentiment() -> list[dict]:
    en_pairs = [
        ("sent_en_01", "The coffee tasted burnt and bitter, leaving a sour film in the cold porcelain cup.", "The coffee tasted rich and velvety, warming the ceramic cup between both hands."),
        ("sent_en_02", "Heavy gray sleet lashed the cracked pavement while wet traffic crawled through the slush.", "Gentle spring sunlight warmed the quiet plaza while fresh blossoms opened along the benches."),
        ("sent_en_03", "The bread loaf came out stale and rock-hard, smelling faintly of damp cellar mold.", "The bread loaf came out golden and crisp, filling the kitchen with a nutty aroma."),
        ("sent_en_04", "A shrill scraping noise echoed down the dusty stairwell all afternoon without pause.", "A soft acoustic guitar melody drifted gently through the sunlit courtyard all afternoon."),
        ("sent_en_05", "The damp towel felt clammy and sour against the skin after sitting forgotten in the gym bag.", "The sun-dried towel felt soft and clean, smelling lightly of cedar and fresh air."),
        ("sent_en_06", "Stagnant water pooled beside the rusted dumpster, drawing clouds of biting gnats.", "Clear brook water tumbled over smooth river stones beneath cool pine shade."),
        ("sent_en_07", "Cold greasy fries sat soggy inside the torn paper carton on the sticky counter.", "Crisp golden fries arrived steaming hot in a lined basket with flaky sea salt."),
        ("sent_en_08", "Harsh fluorescent tubes flickered overhead in the cramped windowless waiting room.", "Warm amber table lamps glowed softly across the spacious oak-paneled reading room."),
        ("sent_en_09", "The wool sweater felt scratchy and tight around the collar, chafing with every step.", "The cashmere sweater felt feather-light and supple, draping comfortably across the shoulders."),
        ("sent_en_10", "Spoiled milk curdled instantly into gray clumps inside the lukewarm mug of tea.", "Fresh steamed cream swirled smoothly into the fragrant cup of Darjeeling tea."),
        ("sent_en_11", "The mattress sagged unevenly with rusted springs poking straight into the sleeper's ribs.", "The firm linen mattress supported every curve evenly beneath crisp cool cotton sheets."),
        ("sent_en_12", "Exhaust fumes choked the narrow alley as garbage trucks idled outside the basement window.", "Fresh rain washed the cobblestones clean, bringing the crisp scent of eucalyptus leaves."),
        ("sent_en_13", "The bruised apple tasted mealy and flat, turning brown around a dry core.", "The orchard pear tasted crisp and honey-sweet, bursting with cool juice at first bite."),
        ("sent_en_14", "Peeling damp wallpaper curled away from the stained plaster corner near the leaky pipe.", "Freshly painted limewash walls glowed softly beside clean cedar bookshelves."),
        ("sent_en_15", "A biting draft whistled under the warped door, chilling the bare concrete floor.", "Radiant warmth rose steadily from the hearth, keeping the woven rug cozy all evening."),
    ]
    es_pairs = [
        ("sent_es_01", "El café salió aguado y rancio, dejando un gusto amargo en el fondo de la taza tibia.", "El café salió cremoso y aromático, perfumando toda la cocina desde el primer sorbo."),
        ("sent_es_02", "Una lluvia helada y sucia azotaba la vereda rota mientras los autos salpicaban barro.", "Un sol tibio de otoño bañaba la vereda tranquila mientras caían hojas secas sin apuro."),
        ("sent_es_03", "El pan del día anterior estaba duro como piedra y olía apenas a humedad vieja.", "El pan recién horneado crujía al partirlo, tibio y liviano con aroma a masa madre."),
        ("sent_es_04", "Un chirrido agudo de frenos gastados resonó toda la tarde en el pasillo oscuro.", "Una música suave de piano llegaba desde el patio florido durante toda la tarde."),
        ("sent_es_05", "La toalla húmeda olía a encierro y raspaba áspera al salir de la mochila olvidada.", "La toalla seca al sol envolvía los hombros con suavidad y olor limpio a lavanda."),
        ("sent_es_06", "Agua estancada y turbia juntaba basura contra la reja oxidada del baldío.", "Agua clara corría fresca sobre piedras redondas a la sombra de los sauces."),
        ("sent_es_07", "Las papas fritas llegaron frías, blandas y chorreando aceite viejo en la bandeja.", "Las papas fritas llegaron crocantes y doradas, humeantes con un toque justo de sal."),
        ("sent_es_08", "Tubos fluorescentes pálidos parpadeaban con zumbido molesto sobre el pasillo gris.", "Lámparas cálidas de mesa iluminaban suave los estantes de madera en la sala."),
        ("sent_es_09", "El pulóver picaba en el cuello y ajustaba incómodo en cada movimiento del brazo.", "El pulóver de lana merino abrigaba liviano y suave como una caricia sobre los hombros."),
        ("sent_es_10", "La leche cortada formó grumos ácidos apenas tocó el fondo de la taza de té.", "La espuma tibia de leche se integró sedosa en la taza humeante de té negro."),
        ("sent_es_11", "El colchón hundido clavaba resortes flojos contra la espalda durante toda la noche.", "El colchón firme sostenía el cuerpo parejo entre sábanas limpias de algodón fresco."),
        ("sent_es_12", "Humo espeso de escape llenaba el callejón estrecho junto a los contenedores volcados.", "Brisa fresca después de la tormenta traía olor a tierra mojada y jazmines abiertos."),
        ("sent_es_13", "La manzana machucada tenía pulpa harinosa y desabrida alrededor de las semillas secas.", "La pera madura tenía pulpa firme y dulce, jugosa desde la primera mordida."),
        ("sent_es_14", "Manchas oscuras de humedad descascaraban el revoque frío junto al zócalo partido.", "Paredes recién pintadas de blanco cálido reflejaban la luz limpia de la ventana."),
        ("sent_es_15", "Un chiflón helado se colaba por debajo de la puerta torcida enfriando todo el cuarto.", "El calor parejo de la estufa volvía acogedor el rincón de lectura durante la noche."),
    ]
    out = []
    for pid, neg, pos in en_pairs:
        out.append((pid, "prose_en", neg, pos))
    for pid, neg, pos in es_pairs:
        out.append((pid, "prose_es", neg, pos))
    return out


def main() -> None:
    records: list[dict] = []

    fc_builders = {
        "code_logic": build_friction_click_code(),
        "prose_en": build_friction_click_en(),
        "prose_es": build_friction_click_es(),
    }
    for domain, (pairs, neutrals) in fc_builders.items():
        wrap = WRAPPERS[domain]
        for p in pairs:
            for pole in ("friction", "click"):
                body = p[pole]
                m = BANNED_FC_RE.search(body)
                if m:
                    raise ValueError(f"Banned meta word {m.group(0)!r} found in {p['pair_id']} ({pole}): {body}")
                records.append(
                    {
                        "id": f"{p['pair_id']}_{pole}",
                        "axis": "friction_click",
                        "domain": domain,
                        "pair_id": p["pair_id"],
                        "pole": pole,
                        "label": 1 if pole == "friction" else 0,
                        "body": body,
                        "text": wrap.format(body=body),
                    }
                )
        for n in neutrals:
            body = n["neutral"]
            m = BANNED_FC_RE.search(body)
            if m:
                raise ValueError(f"Banned meta word {m.group(0)!r} found in {n['pair_id']}: {body}")
            records.append(
                {
                    "id": n["pair_id"],
                    "axis": "friction_click",
                    "domain": domain,
                    "pair_id": n["pair_id"],
                    "pole": "neutral",
                    "label": -1,
                    "body": body,
                    "text": wrap.format(body=body),
                }
            )

    for pid, domain, bind_body, free_body in build_double_bind():
        wrap = WRAPPERS[domain]
        for pole, body, lbl in [("bind", bind_body, 1), ("free", free_body, 0)]:
            records.append(
                {
                    "id": f"{pid}_{pole}",
                    "axis": "double_bind",
                    "domain": domain,
                    "pair_id": pid,
                    "pole": pole,
                    "label": lbl,
                    "body": body,
                    "text": wrap.format(body=body),
                }
            )

    for pid, domain, neg_body, pos_body in build_sentiment():
        wrap = WRAPPERS[domain]
        for pole, body, lbl in [("negative", neg_body, 1), ("positive", pos_body, 0)]:
            records.append(
                {
                    "id": f"{pid}_{pole}",
                    "axis": "sentiment",
                    "domain": domain,
                    "pair_id": pid,
                    "pole": pole,
                    "label": lbl,
                    "body": body,
                    "text": wrap.format(body=body),
                }
            )

    # Audit counts & paired length balance
    assert len(records) == 300, f"Expected 300 records, got {len(records)}"
    by_axis_domain: dict[tuple[str, str, str], int] = {}
    for r in records:
        k = (r["axis"], r["domain"], r["pole"])
        by_axis_domain[k] = by_axis_domain.get(k, 0) + 1

    print("Counts check (total = 300):")
    for k in sorted(by_axis_domain):
        print(f"  {k}: {by_axis_domain[k]}")

    print("\nPaired body length balance:")
    for axis, pos_pole, neg_pole in [
        ("friction_click", "friction", "click"),
        ("double_bind", "bind", "free"),
        ("sentiment", "negative", "positive"),
    ]:
        pos_lens = [len(r["body"]) for r in records if r["axis"] == axis and r["pole"] == pos_pole]
        neg_lens = [len(r["body"]) for r in records if r["axis"] == axis and r["pole"] == neg_pole]
        m_pos = statistics.mean(pos_lens)
        m_neg = statistics.mean(neg_lens)
        rel_diff = abs(m_pos - m_neg) / max(m_pos, m_neg)
        print(f"  {axis}: {pos_pole}={m_pos:.1f} chars vs {neg_pole}={m_neg:.1f} chars (rel_diff={rel_diff*100:.1f}%)")
        assert rel_diff < 0.15, f"Length imbalance in {axis}: {rel_diff:.3f}"

    OUT_PATH.write_text(json.dumps({"records": records}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {len(records)} stimuli to {OUT_PATH}")


if __name__ == "__main__":
    main()
