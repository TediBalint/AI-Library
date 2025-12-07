using AI_Library.Utils;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace AI_Library.Machine_Learning.Neural_Networks.Engine
{
	public class Neuron
	{
		
		private List<Value> w;
		private Value b;
		private Func<Value, Value> activation;
		public Neuron(int inputs, Func<Value, Value>? _activation = null, WeightInitMode weightInitMode = WeightInitMode.Kaiming)
		{
			if (_activation == null) activation = Functional.Identity;
			else activation = _activation;
			(w,b) = WeightInitializer.GenNeuronWeights(inputs, weightInitMode);
		}
		public Value Forward(List<Value> x)
		{
			Value act = b;
			for (int i = 0; i < x.Count; i++) act += w[i] * x[i];
			Value output = activation(act);
			return output;
		}
		public List<Value> Parameters() => new List<Value>(w) { b };
	}
}
