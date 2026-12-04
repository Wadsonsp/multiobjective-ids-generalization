"""Formatação de números no padrão brasileiro, para figuras e notas."""


def milhar(valor):
    """1986745 -> '1.986.745'."""
    return f'{int(valor):,}'.replace(',', '.')


def br(valor, casas=3):
    """0.96221 -> '0,962'."""
    return f'{valor:.{casas}f}'.replace('.', ',')


def pct(parte, total, casas=1):
    """Percentual com vírgula: pct(1, 4) -> '25,0 %'. Total zero vira '0,0 %'."""
    return br(100 * parte / total if total else 0.0, casas) + ' %'
