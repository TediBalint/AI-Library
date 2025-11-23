using AI_Library.Utils;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace AI_Library.Model.Engine
{
	public class Neuron
	{
		private List<Value> w;
		private Value b;
		private Func<Value, Value> activation;

		public Neuron(int inputs, Func<Value, Value>? _activation = null)
		{
			if (_activation == null) activation = Functional.Identity;
			else activation = _activation;
			w = new List<Value>();
			double scale = Math.Sqrt(2.0 / inputs); 
			for (int i = 0; i < inputs; i++)
			{
				Value randomValue = new Value((Random.Shared.NextDouble() * 2 - 1) * scale, _label:"w");
				w.Add(randomValue);
			}
			b = 0.0;b.label = "b";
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
