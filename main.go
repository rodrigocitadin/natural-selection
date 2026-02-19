package main

import (
	"fmt"
	"math"
	"math/rand/v2"
	"sort"

	"gonum.org/v1/gonum/mat"
)

const (
	EnergyPerFoodChunk = 40.0
	SigmoidSteepness   = 10.0
	SigmoidMidpoint    = 0.3

	MutationRate  = 0.05
	MutationShift = 0.25
	BaseEnergy    = 20.0

	FoodRegenMin = 10.0
	FoodRegenMax = 100.0
)

type Species struct {
	ID      int
	DNA     Genome
	Energy  float64
	Fitness float64
	IsAlive bool
}

type World struct {
	Generation      int
	FoodQuantity    float64
	MaxFoodQuantity float64
	WorldSize       float64
	Hostility       float64
	PredatorRate    float64
}

type Genome struct {
	Speed        float64
	Strength     float64
	Defense      float64
	Intelligence float64
	Size         float64
}

func (g *Genome) CalculateBasalMetabolism(hostility float64) float64 {
	flatLivingCost := 20.0

	traitCost := math.Pow(g.Speed, 2) +
		math.Pow(g.Strength, 2) +
		math.Pow(g.Defense, 2) +
		math.Pow(g.Intelligence, 2)

	return flatLivingCost + (traitCost * 20.0 * g.Size * hostility)
}

func (w *World) RegenerateFood() {
	regenAmount := FoodRegenMin + rand.Float64()*(FoodRegenMax-FoodRegenMin)
	w.FoodQuantity += regenAmount

	if w.FoodQuantity > w.MaxFoodQuantity {
		w.FoodQuantity = w.MaxFoodQuantity
	}
}

func simulateSurvivalPhase(pop []Species, world *World) {
	n := len(pop)
	if n == 0 {
		return
	}

	for i := range pop {
		if !pop[i].IsAlive {
			continue
		}
		cost := pop[i].DNA.CalculateBasalMetabolism(world.Hostility)
		pop[i].Energy -= cost
	}

	dataP := make([]float64, n*2)
	for i, sp := range pop {
		if sp.IsAlive {
			dataP[i*2] = sp.DNA.Speed
			dataP[i*2+1] = sp.DNA.Intelligence
		}
	}
	P := mat.NewDense(n, 2, dataP)

	dataW := []float64{0.6, 0.4}
	W := mat.NewDense(2, 1, dataW)

	var S mat.Dense
	S.Mul(P, W)

	baseRate := world.FoodQuantity / world.WorldSize

	for i := range n {
		if !pop[i].IsAlive {
			continue
		}

		score := S.At(i, 0)
		probMultiplier := 1.0 / (1.0 + math.Exp(-SigmoidSteepness*(score-SigmoidMidpoint)))
		finalChance := probMultiplier * baseRate

		if rand.Float64() <= finalChance && world.FoodQuantity > 0 {
			pop[i].Energy += EnergyPerFoodChunk
			world.FoodQuantity--
			pop[i].Fitness += 1.0
		}

		evasionChance := (pop[i].DNA.Speed*0.5 + pop[i].DNA.Defense*0.5)
		if rand.Float64() < world.PredatorRate && rand.Float64() > evasionChance {
			pop[i].Energy = 0
		}

		if pop[i].Energy <= 0 {
			pop[i].IsAlive = false
			pop[i].Fitness = 0
		}
	}
}

func simulateReproductionPhase(pop []Species) []Species {
	alive := make([]Species, 0, len(pop))
	for _, p := range pop {
		if p.IsAlive {
			alive = append(alive, p)
		}
	}

	if len(alive) == 0 {
		return nil
	}

	sort.Slice(alive, func(i, j int) bool {
		return alive[i].Fitness > alive[j].Fitness
	})

	half := len(alive) / 2
	if half == 0 {
		half = 1
	}
	parents := alive[:half]

	nextGen := make([]Species, 0, len(pop))

	for _, p := range parents {
		p.Fitness = 0
		p.Energy = BaseEnergy
		nextGen = append(nextGen, p)
	}

	numChildren := len(pop) - len(nextGen)

	for range numChildren {
		p1 := parents[rand.IntN(len(parents))]
		p2 := parents[rand.IntN(len(parents))]

		childDNA := uniformCrossover(p1.DNA, p2.DNA)
		mutateDNA(&childDNA)

		child := Species{
			ID:      rand.Int(),
			DNA:     childDNA,
			Energy:  BaseEnergy,
			Fitness: 0,
			IsAlive: true,
		}
		nextGen = append(nextGen, child)
	}

	return nextGen
}

func uniformCrossover(a, b Genome) Genome {
	child := Genome{}
	if rand.Float64() < 0.5 {
		child.Speed = a.Speed
	} else {
		child.Speed = b.Speed
	}
	if rand.Float64() < 0.5 {
		child.Strength = a.Strength
	} else {
		child.Strength = b.Strength
	}
	if rand.Float64() < 0.5 {
		child.Defense = a.Defense
	} else {
		child.Defense = b.Defense
	}
	if rand.Float64() < 0.5 {
		child.Intelligence = a.Intelligence
	} else {
		child.Intelligence = b.Intelligence
	}
	if rand.Float64() < 0.5 {
		child.Size = a.Size
	} else {
		child.Size = b.Size
	}
	return child
}

func mutateDNA(g *Genome) {
	clamp := func(val float64) float64 {
		if val < 0.1 {
			return 0.1
		}

		if val > 1 {
			return 0.99
		}

		return val
	}

	if rand.Float64() < MutationRate {
		g.Speed = clamp(g.Speed + (rand.Float64()*2-1)*MutationShift)
	}
	if rand.Float64() < MutationRate {
		g.Strength = clamp(g.Strength + (rand.Float64()*2-1)*MutationShift)
	}
	if rand.Float64() < MutationRate {
		g.Defense = clamp(g.Defense + (rand.Float64()*2-1)*MutationShift)
	}
	if rand.Float64() < MutationRate {
		g.Intelligence = clamp(g.Intelligence + (rand.Float64()*2-1)*MutationShift)
	}
	if rand.Float64() < MutationRate {
		g.Size = clamp(g.Size + (rand.Float64()*2-1)*MutationShift)
	}
}

func simulateCoEvolutionPhase(pop []Species, world *World) {
	if len(pop) == 0 {
		return
	}

	var totalSpeed, totalSize, totalDefense, totalInt float64
	for _, p := range pop {
		totalSpeed += p.DNA.Speed
		totalSize += p.DNA.Size
		totalDefense += p.DNA.Defense
		totalInt += p.DNA.Intelligence
	}

	popSize := float64(len(pop))
	avgSpeed := totalSpeed / popSize
	avgSize := totalSize / popSize
	avgDefense := totalDefense / popSize
	avgInt := totalInt / popSize

	world.Hostility = 1.0 + (avgSize * 0.1) + (avgSpeed * 0.05)

	newPredatorRate := 0.1 + (avgDefense * 0.05)
	if newPredatorRate > 0.8 {
		newPredatorRate = 0.8
	}
	world.PredatorRate = newPredatorRate

	foodPenalty := avgInt * 100.0
	world.MaxFoodQuantity = 10000.0 - foodPenalty
	if world.MaxFoodQuantity < 1000.0 {
		world.MaxFoodQuantity = 1000.0
	}

	fmt.Printf("   [Co-Evolution] Avg Stats -> Spd: %.2f | Size: %.2f | Def: %.2f | Int: %.2f\n", avgSpeed, avgSize, avgDefense, avgInt)
	fmt.Printf("   [Co-Evolution] New World Rates -> Hostility: %.2f | PredatorRate: %.0f%% | Max Food: %.0f\n", world.Hostility, world.PredatorRate*100, world.MaxFoodQuantity)
}

func simulateCataclysmPhase(pop []Species, world *World) {
	if len(pop) == 0 {
		return
	}

	event := rand.IntN(4)

	switch event {
	case 0:
		fmt.Println("   !!! CATACLYSM: Ice Age !!! (Small species freeze)")
		world.Hostility *= 3.0
		for i := range pop {
			if pop[i].IsAlive && pop[i].DNA.Size < 0.5 {
				pop[i].IsAlive = false
			}
		}
	case 1:
		fmt.Println("   !!! CATACLYSM: Meteor Strike !!! (Massive food loss, 50% random wipeout)")
		world.FoodQuantity *= 0.1
		for i := range pop {
			if pop[i].IsAlive && rand.Float64() < 0.5 {
				pop[i].IsAlive = false
			}
		}
	case 2:
		fmt.Println("   !!! CATACLYSM: Extreme Drought !!! (Only highly intelligent species survive)")
		world.FoodQuantity *= 0.3
		for i := range pop {
			if pop[i].IsAlive && pop[i].DNA.Intelligence < 0.7 {
				pop[i].IsAlive = false
			}
		}
	case 3:
		fmt.Println("   !!! CATACLYSM: Alien / Apex Predator Invasion !!! (Big and slow are hunted)")
		world.PredatorRate = 0.95
		for i := range pop {
			if pop[i].IsAlive && pop[i].DNA.Size > 0.6 && pop[i].DNA.Speed < 0.8 {
				pop[i].IsAlive = false
			}
		}
	}
}

func main() {
	world := &World{
		Generation:      1,
		FoodQuantity:    5000.0,
		MaxFoodQuantity: 10000.0,
		WorldSize:       50000.0,
		Hostility:       1.0,
		PredatorRate:    0.25,
	}

	populationSize := 10000
	population := make([]Species, populationSize)

	for i := range populationSize {
		population[i] = Species{
			ID: i,
			DNA: Genome{
				Speed:        rand.Float64()*0.5 + 0.1,
				Strength:     rand.Float64()*0.5 + 0.1,
				Defense:      rand.Float64()*0.5 + 0.1,
				Intelligence: rand.Float64()*0.5 + 0.1,
				Size:         rand.Float64()*0.5 + 0.1,
			},
			Energy:  BaseEnergy,
			Fitness: 0,
			IsAlive: true,
		}
	}

	totalGenerations := 1000

	for gen := 1; gen <= totalGenerations; gen++ {
		world.Generation = gen
		world.RegenerateFood()

		simulateSurvivalPhase(population, world)

		aliveCount := 0
		totalFitness := 0.0
		for _, p := range population {
			if p.IsAlive {
				aliveCount++
				totalFitness += p.Fitness
			}
		}

		if aliveCount == 0 {
			fmt.Printf("[Gen %d] EXTINCTION: All species have died. Ending simulation.\n", gen)
			break
		}

		avgFitness := totalFitness / float64(aliveCount)
		fmt.Printf("[Gen %d] Alive: %d/%d | Avg Fitness: %.2f | Food: %.0f/%.0f\n",
			gen, aliveCount, populationSize, avgFitness, world.FoodQuantity, world.MaxFoodQuantity)

		population = simulateReproductionPhase(population)

		if gen%10 == 0 {
			simulateCoEvolutionPhase(population, world)
		}
		if gen%500 == 0 {
			simulateCataclysmPhase(population, world)
		}
	}
}
