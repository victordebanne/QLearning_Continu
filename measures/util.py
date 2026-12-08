from QLC import dist, add_state_action

def cross_test(model, goal, departure, states_range, actions_range, success_radius):
    #parcours sans exploration, à l'aide de la fonction Q
    state = departure
    steps = [state]
    pas = 0
    while True:
        if dist(state, goal) < success_radius or pas > 50:
            if pas > 50 :
                return 0
            else : return 1

        else : 
            action = model.max_A(state)
            state = add_state_action(state, action, states_range, actions_range)
            steps.append(state)
            pas += 1