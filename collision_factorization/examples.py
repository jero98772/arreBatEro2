from sympy import nextprime

sizes = [15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 30, 40, 50, 60, 70, 80, 100, 150]

for digits in sizes:
    p = nextprime(10 ** (digits - 1) + 123456789123)
    q = nextprime(10 ** (digits - 1) + 987654321987)
    n = p * q

    print(f"\nN ({len(str(n))} dígitos):")
    print(n)
    print(f"Factores: {len(str(p))} y {len(str(q))} dígitos")
