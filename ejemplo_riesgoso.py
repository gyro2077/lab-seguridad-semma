def funcion_rara(x, y):
    total = 0
    for i in range(x):
        if i % 2 == 0:
            if y > 10:
                total += i * y
            else:
                total -= i * y
        else:
            if y < 5:
                total += i
            else:
                for j in range(y):
                    if j % 3 == 0:
                        total += j
                    else:
                        total -= j
    return total