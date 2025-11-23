using AI_Library.Model.Engine;


namespace AI_Library.Model.Layers
{
	public interface ILayer
	{
		public List<Value> Forward(List<Value> x);
		public List<Value> Parameters();
	}
}
