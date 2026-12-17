def start():
    from random import randint
    return randint(1, 20)

def feedback(value, target):
    if value < target:
        return "больше"
    if value > target:
        return "меньше"
    return "Верно!"

target = start()
for _ in range(5):
    value = int(input("Число: "))
    print(feedback(value, target))
    if value == target:
        break
else:
    print("Ответ:", target)
