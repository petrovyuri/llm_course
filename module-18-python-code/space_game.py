from random import choice
word = choice("луна марс комета".split())
print("Прочти наоборот:", word[::-1])
for turn in range(3):
    if input("> ").strip().lower() == word:
        print("Победа!")
        break
    print("Мимо")
else:
    print("Ответ:", word)
