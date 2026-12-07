"""コマンドラインツール（fp64_metal）の計算結果を、有理数演算による独立した期待値とビット単位で比較する。"""

import math
import random
import struct
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path


@dataclass
class Case:
    """検証用の入力行列と計算条件をまとめたデータ。

    Attributes:
        name: テストケースの名前。
        m: 出力行列Cの行数。
        n: 出力行列Cの列数。
        k: 内積の項数（Aの列数およびBの行数）。
        a: 行優先で並べた入力行列Aの要素。
        b: 行優先で並べた入力行列Bの要素。
        batch: 1回のバッチで処理するCの行数。
        fused: CRTの表現範囲を超えるか非有限値を含むため、FMAの逐次丸めで期待値を求める場合はTrue。
    """

    name: str
    m: int
    n: int
    k: int
    a: list[float]
    b: list[float]
    batch: int = 256
    fused: bool = False


def round_fraction(value):
    """有理数を最近接偶数丸めで倍精度浮動小数点数（FP64）に変換する。

    Args:
        value: 丸める対象の有理数。

    Returns:
        FP64に丸めた値。表現可能な範囲を超える場合は符号に応じた無限大を返す。
    """
    try:
        return float(value)
    except OverflowError:
        return -math.inf if value < 0 else math.inf


def fused_result(a, b, c):
    """浮動小数点の乗算を使わずに、積和演算 fma(a, b, c) の期待値を求める。

    Args:
        a: 第1の乗数。
        b: 第2の乗数。
        c: 加数。

    Returns:
        厳密な積 a * b と加数 c の和を1回だけ最近接偶数丸めした値。
    """
    if any(math.isnan(value) for value in (a, b, c)):
        return math.nan
    negative = math.copysign(1, a) != math.copysign(1, b)
    if math.isinf(a) or math.isinf(b):
        if a == 0 or b == 0 or (math.isinf(c) and negative != (c < 0)):
            return math.nan
        return -math.inf if negative else math.inf
    if math.isinf(c):
        return c
    exact = Fraction(a) * Fraction(b) + Fraction(c)
    if exact == 0:
        return -0.0 if (a == 0 or b == 0) and c == 0 and negative and math.copysign(1, c) < 0 else 0.0
    return round_fraction(exact)


def exact_result(case):
    """仕様で定めた内積の丸め規則に従って、出力行列の期待値のバイト列を求める。

    Args:
        case: 検証するテストケース。

    Returns:
        出力行列の各要素をリトルエンディアンのFP64で表したバイト列。
    """
    output = bytearray()
    for i in range(case.m):
        for j in range(case.n):
            if case.fused:
                rounded = 0.0
                for t in range(case.k):
                    rounded = fused_result(case.a[i * case.k + t], case.b[t * case.n + j], rounded)
            else:
                exact = sum((Fraction(case.a[i * case.k + t]) * Fraction(case.b[t * case.n + j])
                             for t in range(case.k)), Fraction(0))
                rounded = round_fraction(exact)
            output.extend(struct.pack("<Q", 0x7ff8000000000000) if math.isnan(rounded) else struct.pack("<d", rounded))
    return bytes(output)


def matrix_cases():
    """丸め境界や計算経路が切り替わる条件を網羅したテストケースを作成する。

    Returns:
        検証するテストケースのリスト。
    """
    tiny = 2.0**-1074
    minimum = 2.0**-1022
    largest = float.fromhex("0x1.fffffffffffffp1023")
    cases = [
        Case("一要素の負の積", 1, 1, 1, [-1.25], [3.5]),
        Case("ゼロの行と列", 2, 2, 2, [0.0, -0.0, 2, -3], [0, 4, -0.0, 5]),
        Case("空の出力の行", 0, 3, 2, [], [1.0] * 6),
        Case("空の出力の列", 3, 0, 2, [1.0] * 6, []),
        Case("空の内積は正のゼロ", 2, 3, 0, [], []),
        Case("保持する仮数が偶数の中間値", 1, 1, 2, [1.0, 2.0**-53], [1, 1]),
        Case("保持する仮数が奇数の中間値", 1, 1, 2, [math.nextafter(1, 2), 2.0**-53], [1, 1]),
        Case("中間値より下位の非ゼロの桁", 1, 1, 3, [1, 2.0**-53, 2.0**-100], [1, 1, 1]),
        Case("仮数の繰り上がり", 1, 1, 2, [math.nextafter(2, 1), 2.0**-53], [1, 1]),
        Case("最小の非正規化数", 1, 1, 1, [tiny], [1]),
        Case("最小の非正規化数の半分", 1, 1, 1, [minimum], [2.0**-53]),
        Case("負の値のゼロへの丸め", 1, 1, 1, [-minimum], [2.0**-53]),
        Case("多倍長語数を大きく超える深いアンダーフロー", 2, 1, 1, [2.0**-1000, -2.0**-1000], [2.0**-1000]),
        Case("非正規化数へ直接丸める", 1, 1, 2, [minimum, tiny], [2.0**-53, 2.0**-53]),
        Case("非正規化数から正規化数への境界", 1, 1, 2, [minimum, -tiny], [1, 0.5]),
        Case("最大の有限値", 1, 1, 1, [largest], [1]),
        Case("正負のオーバーフロー", 2, 1, 1, [largest, -largest], [2]),
        Case("打ち消しで残る小さい項", 1, 1, 3, [1, -1, 2.0**-80], [1, 1, 1]),
        Case("指数差が大きい乗数の積", 1, 1, 2, [1, 2.0**-80], [0, 2.0**80]),
        Case("大きな積の厳密な打ち消し", 1, 1, 2, [largest, -largest], [2, 2]),
        Case("CRTで表せる広い整数の積", 1, 1, 2, [1, 2.0**-168], [1, 2.0**-168]),
        Case("CRTの範囲を超える整数の積", 1, 1, 2, [1, 2.0**-169], [1, 2.0**-169], fused=True),
        Case("全有限範囲の小さい項を保持する", 1, 1, 2, [largest, tiny], [0, 1], fused=True),
        Case("指数が逆向きの全有限範囲の積", 1, 1, 2, [largest, tiny], [tiny, largest]),
        Case("指数調整した内積は最後に一度だけ丸める", 1, 1, 3,
             [2.0**500, 2.0**-500, 2.0**500], [2.0**-447, 2.0**500, -2.0**-447]),
        Case("指数調整した大きな積の厳密な打ち消し", 1, 1, 2,
             [2.0**1000, -2.0**30], [2.0**30, 2.0**1000]),
        Case("指数調整で極小値とゼロの符号を保つ", 3, 2, 3,
             [0, 2.0**-500, 0, 0, -tiny, 0, 2.0**-500, 2.0**500, 2.0**-500],
             [2.0**500, 2.0**-500, 2.0**-500, 0, 2.0**500, 0], batch=1),
        Case("指数調整しても広い内積の逐次丸め", 1, 1, 2,
             [1 + 2.0**-27, 2.0**-200], [1 - 2.0**-27, -2.0**-200], fused=True),
        Case("積和演算は積を途中で丸めない", 1, 1, 3,
             [largest, -1, 1 + 2.0**-27], [0, 1, 1 - 2.0**-27], fused=True),
        Case("積和演算の中間値は偶数へ丸める", 3, 1, 3,
             [largest, 1, 2.0**-53,
              largest, math.nextafter(1, 2), 2.0**-53,
              largest, math.nextafter(2, 1), 2.0**-53], [0, 1, 1], fused=True),
        Case("積和演算での打ち消しは正のゼロ", 2, 1, 3,
             [largest, 1, -1, largest, -1, 1], [0, 1, 1], fused=True),
        Case("積の範囲を超えた値を加数が打ち消す", 1, 1, 3,
             [tiny, -largest, largest], [0, 1, 1.5], fused=True),
        Case("積和演算の負のアンダーフロー", 1, 1, 2, [largest, -tiny], [0, 0.5], fused=True),
        Case("積和演算の正規化数への繰り上がり", 1, 1, 3,
             [largest, minimum, -tiny], [0, 1, 0.5], fused=True),
        Case("NaNの静寂化と正規化", 2, 2, 1,
             [struct.unpack("<d", struct.pack("<Q", 0xfff0000000000001))[0], 1], [1, math.nan], fused=True),
        Case("正負の無限大とゼロの積", 2, 3, 1, [math.inf, -math.inf], [math.inf, -1, -0.0], fused=True),
        Case("反対符号の無限大の和", 1, 1, 2, [math.inf, -math.inf], [1, 1], fused=True),
        Case("無限大の和と符号付きゼロ", 2, 2, 2, [math.inf, 1, -0.0, -0.0], [1, -0.0, 1, 0.0], fused=True),
        Case("INT32の内積を分割する長さ", 1, 1, 131073, [0.5] * 131073, [0.5] * 131073),
    ]
    a = [0.5, -0.5, 0.5] * 64 + [0.5, -0.25, 0.5]
    b = [0.5] * 129 + [0.5] * 64 + [0.25] * 64 + [17 / 32 + 2.0**-40] + [0.5] * 129
    cases.append(Case("下位ゼロビット数が異なる行と列の積", 65, 129, 3, a, b))
    random_source = random.Random(17)
    for name, m, n, k, batch, spread, fused in [
        ("タイルの端にある長方形", 35, 37, 33, 256, 3, False),
        ("作業領域の再利用と端の行", 11, 7, 19, 3, 4, False),
        ("二次元の入力の処理範囲", 2, 257, 257, 1, 2, False),
        ("行と列で異なる指数の幅", 5, 9, 13, 2, 15, False),
        ("広い指数の分布", 17, 19, 65, 2, 1000, True),
    ]:
        a = [math.ldexp(random_source.uniform(-1, 1), random_source.randint(-spread, spread)) for _ in range(m * k)]
        b = [math.ldexp(random_source.uniform(-1, 1), random_source.randint(-spread, spread)) for _ in range(k * n)]
        cases.append(Case(name, m, n, k, a, b, batch, fused))
    m, n, k = 35, 37, 65
    shifts = [-900, -500, 0, 500, 900]
    a = [math.ldexp(random_source.uniform(-1, 1), shifts[inner % len(shifts)])
         for row in range(m) for inner in range(k)]
    b = [math.ldexp(random_source.uniform(-1, 1), -shifts[inner % len(shifts)])
         for inner in range(k) for column in range(n)]
    cases.append(Case("指数が逆向きの長方形の厳密な積", m, n, k, a, b, batch=7))
    a = [1.0] * (17 * 33)
    b = [1.0] * (33 * 19)
    a[-1], b[-1] = tiny, largest
    cases.append(Case("末尾の行と列を含む積和演算", 17, 19, 33, a, b, 1, True))
    return cases


def run_case(executable, directory, case):
    """コマンドラインツールの出力と、独立して求めた期待値の全ビットが一致するかを検証する。

    Args:
        executable: ビルド済みの実行ファイルのパス。
        directory: 入出力用の一時ファイルを置くディレクトリー。
        case: 検証するテストケース。
    """
    a_path, b_path, c_path = (directory / name for name in ("a.bin", "b.bin", "c.bin"))
    a_path.write_bytes(struct.pack(f"<{len(case.a)}d", *case.a))
    b_path.write_bytes(struct.pack(f"<{len(case.b)}d", *case.b))
    expected = exact_result(case)
    command = [str(executable), "multiply", str(case.m), str(case.n), str(case.k), str(a_path), str(b_path), str(c_path), str(case.batch)]
    process = subprocess.run(command, capture_output=True, text=True, timeout=60)
    if process.returncode:
        raise AssertionError(f"{case.name}: {process.stderr}")
    actual = c_path.read_bytes()
    if actual != expected:
        for index in range(len(expected) // 8):
            observed, wanted = actual[index * 8 : (index + 1) * 8], expected[index * 8 : (index + 1) * 8]
            if observed != wanted:
                raise AssertionError(f"{case.name}, 要素{index}: {observed.hex()} != {wanted.hex()}")
        raise AssertionError(f"{case.name}: 出力の長さが一致しません。")
    print(f"成功: {case.name}", flush=True)


def rejected_inputs(executable, directory):
    """不正な入力が仕様どおりに拒否されることを確認する。

    Args:
        executable: ビルド済みの実行ファイルのパス。
        directory: 入出力用の一時ファイルを置くディレクトリー。
    """
    a_path, b_path, c_path = (directory / name for name in ("a.bin", "b.bin", "c.bin"))
    for name, a_bytes, batch in [
        ("行列ファイルの長さ", b"", 256),
        ("ゼロの行のまとまりの大きさ", struct.pack("<d", 1), 0),
    ]:
        a_path.write_bytes(a_bytes)
        b_path.write_bytes(struct.pack("<d", 1))
        c_path.unlink(missing_ok=True)
        command = [str(executable), "multiply", "1", "1", "1", str(a_path), str(b_path), str(c_path), str(batch)]
        process = subprocess.run(command, capture_output=True, text=True, timeout=60)
        if process.returncode == 0 or not process.stderr.strip() or c_path.exists():
            raise AssertionError(f"拒否できませんでした: {name}")
        print(f"成功: {name}の拒否", flush=True)


def main():
    """一時ディレクトリーを作成し、数値精度の検証と不正入力の拒否テストを実行する。"""
    executable = Path(sys.argv[1]).resolve()
    with tempfile.TemporaryDirectory() as directory:
        for case in matrix_cases():
            run_case(executable, Path(directory), case)
        rejected_inputs(executable, Path(directory))


if __name__ == "__main__":
    main()
