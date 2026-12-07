DOCS = []

def F(anchor, q, a, h, c):
    return dict(anchor=anchor, q=q, a=a, h=h, c=c)

def doc(id, dept, clr, title, owner, s1, s2, facts):
    DOCS.append(dict(id=id, dept=dept, clr=clr, title=title, owner=owner,
                     sections=[s1, s2], facts=facts))
