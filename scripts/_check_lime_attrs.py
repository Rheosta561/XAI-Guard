from lime.lime_base import Explanation
attrs = [a for a in dir(Explanation) if not a.startswith('_')]
for a in attrs:
    print(a)
