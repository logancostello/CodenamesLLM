from board import Board, Team, score_guesses
from guesser import Guesser

b = Board(5)
g = Guesser()

print(b.blue)
print(b.red)
print(b.bystanders)
print(b.assassin)

hint = input()
number = input()

guesses = g.guess(hint, int(number), b)
print(guesses)

score = score_guesses(b, guesses, Team.BLUE)
print(score)